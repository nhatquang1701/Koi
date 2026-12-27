#!/usr/bin/env bash
# Koi Lichess bot control (macOS).
#
#   koi-bot.sh install [--token TOKEN]   clone/refresh lichess-bot, make the
#                                        venv, install the engine, write config
#   koi-bot.sh start | stop | restart    run or stop the bot
#   koi-bot.sh status                    version, pid state, recent log
#   koi-bot.sh reconfigure               rewrite config.yml from current settings
#   koi-bot.sh update [--force]          install the newest Koi release and
#                                        restart the bot when it changed
#   koi-bot.sh logs [N]                  tail the bot log
#   koi-bot.sh tournaments               inspect scopes, bot teams, and eligible tournaments
#   koi-bot.sh join-team <team>          join an open Lichess bot team
#   koi-bot.sh join-tournament <id|url>  join a Lichess Arena or Swiss tournament
#   koi-bot.sh quota                     inspect rolling 24h bot-vs-bot quota and active pacing tier
#   koi-bot.sh brain                     inspect live smart governor: tournament phase, quota & compute
#   koi-bot.sh set-token <token>         update OAuth token (chmod 600), rewrite config, check scopes
#   koi-bot.sh install-launchd           start at login, restart on crash,
#                                        check for a new release every hour, and
#                                        autostart only when the Mac is idle
#   koi-bot.sh autostart                 start when idle/light, pause under
#                                        heavy load unless a game is in progress
#   koi-bot.sh sprt-mode [on|off|status] toggle SPRT match lock (disables autostart
#                                        and stops the bot once any game finishes)
#   koi-bot.sh uninstall-launchd         remove those agents
#
# The lichess-bot bridge itself is https://github.com/lichess-bot-devs/lichess-bot
# (AGPLv3); this script only wires a Koi build into it.
set -euo pipefail

BOT_HOME="${KOI_BOT_HOME:-$HOME/koi-bot}"
UPSTREAM="https://github.com/lichess-bot-devs/lichess-bot.git"
REPO="nhatquang1701/Koi"
ENGINE_DIR="$BOT_HOME/engines"
ENGINE="$ENGINE_DIR/koi"
NET="$ENGINE_DIR/koi.nnue"
CONFIG="$BOT_HOME/config.yml"
TOKEN_FILE="$BOT_HOME/token"
PID_FILE="$BOT_HOME/bot.pid"
LOG_DIR="$BOT_HOME/logs"
BOT_LOG="$LOG_DIR/bot.log"
UPDATE_LOG="$LOG_DIR/update.log"
VERSION_FILE="$ENGINE_DIR/VERSION"
CLONE="$BOT_HOME/lichess-bot"
LABEL="org.koi.lichess-bot"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
UPDATE_LABEL="org.koi.lichess-bot-update"
UPDATE_PLIST="$HOME/Library/LaunchAgents/$UPDATE_LABEL.plist"
AUTOSTART_LABEL="org.koi.lichess-bot-autostart"
AUTOSTART_PLIST="$HOME/Library/LaunchAgents/$AUTOSTART_LABEL.plist"
AUTOSTART_LOG="$LOG_DIR/autostart.log"
SPRT_HOLD_FILE="$BOT_HOME/sprt-hold"
CONCURRENCY="${KOI_BOT_CONCURRENCY:-8}"
HUMAN_RESERVED_SLOTS="${KOI_BOT_HUMAN_SLOTS:-4}"
CHALLENGE_PREFERENCE="${KOI_BOT_CHALLENGE_PREFERENCE:-human}"
THREADS="${KOI_BOT_THREADS:-1}"
HASH_MB="${KOI_BOT_HASH:-128}"
SOLO_THREADS="${KOI_BOT_SOLO_THREADS:-4}"
SOLO_HASH_MB="${KOI_BOT_SOLO_HASH:-512}"
TWO_GAME_THREADS="${KOI_BOT_CONCURRENT_THREADS:-2}"
TWO_GAME_HASH_MB="${KOI_BOT_CONCURRENT_HASH:-256}"
QUAD_THREADS="${KOI_BOT_QUAD_THREADS:-$THREADS}"
QUAD_HASH_MB="${KOI_BOT_QUAD_HASH:-$HASH_MB}"
HUMAN_LIGHT_MODE="${KOI_BOT_HUMAN_LIGHT_MODE:-true}"
HUMAN_THREADS="${KOI_BOT_HUMAN_THREADS:-1}"
HUMAN_HASH_MB="${KOI_BOT_HUMAN_HASH:-64}"
HUMAN_PONDER="${KOI_BOT_HUMAN_PONDER:-false}"
HUMAN_NICE="${KOI_BOT_HUMAN_NICE:-10}"
TOURNAMENT_THREADS="${KOI_BOT_TOURNAMENT_THREADS:-4}"
TOURNAMENT_HASH_MB="${KOI_BOT_TOURNAMENT_HASH:-512}"
TOURNAMENT_YIELD_THREADS="${KOI_BOT_TOURNAMENT_YIELD_THREADS:-1}"
TOURNAMENT_YIELD_HASH_MB="${KOI_BOT_TOURNAMENT_YIELD_HASH:-128}"
TOURNAMENT_YIELD_NICE="${KOI_BOT_TOURNAMENT_YIELD_NICE:-5}"
DYNAMIC_CONTEMPT="${KOI_BOT_DYNAMIC_CONTEMPT:-true}"
DYNAMIC_RESOURCES="${KOI_BOT_DYNAMIC_RESOURCES:-true}"
ACTIVE_ENGINES_DIR="$BOT_HOME/.active-engines"
TOURNAMENT_STATE_FILE="$BOT_HOME/.tournament-state.json"
MATCHMAKING="${KOI_BOT_MATCHMAKING:-true}"
ALLOW_DURING_GAMES="${KOI_BOT_ALLOW_DURING_GAMES:-true}"
MATCHMAKING_TIMEOUT="${KOI_BOT_MATCHMAKING_TIMEOUT:-1}"
DURING_GAME_WAIT_S="${KOI_BOT_DURING_GAME_WAIT_S:-60}"
MATCHMAKING_MIN_RATING="${KOI_BOT_MIN_RATING:-0}"
MATCHMAKING_MAX_RATING="${KOI_BOT_MAX_RATING:-4000}"
MATCHMAKING_RATING_DIFF="${KOI_BOT_RATING_DIFF:-null}"
MATCHMAKING_RATING_PREF="${KOI_BOT_RATING_PREFERENCE:-none}"
OFFER_DRAW="${KOI_BOT_OFFER_DRAW:-true}"
OFFER_DRAW_MOVES="${KOI_BOT_OFFER_DRAW_MOVES:-8}"
OFFER_DRAW_PIECES="${KOI_BOT_OFFER_DRAW_PIECES:-8}"
TOURNAMENTS="${KOI_BOT_TOURNAMENTS:-true}"
TOURNAMENT_TEAMS="${KOI_BOT_TOURNAMENT_TEAMS:-daily-bot-tournaments,lichess-bots,bots-fan-club,darkonbot}"
AUTO_JOIN_TEAMS="${KOI_BOT_AUTO_JOIN_TEAMS:-true}"
TOURNAMENT_SWISS="${KOI_BOT_TOURNAMENT_SWISS:-true}"
TOURNAMENT_JOIN_HORIZON_S="${KOI_BOT_TOURNAMENT_JOIN_HORIZON_S:-172800}"
TOURNAMENT_POLL_S="${KOI_BOT_TOURNAMENT_POLL_S:-300}"
TOURNAMENT_PAIR_S="${KOI_BOT_TOURNAMENT_PAIR_S:-45}"
TOURNAMENT_PREP_S="${KOI_BOT_TOURNAMENT_PREP_S:-2700}"
TOURNAMENT_DRAIN_S="${KOI_BOT_TOURNAMENT_DRAIN_S:-900}"
TOURNAMENT_EXCLUSIVE_BOTS="${KOI_BOT_TOURNAMENT_EXCLUSIVE_BOTS:-true}"
QUOTA_PACING="${KOI_BOT_QUOTA_PACING:-true}"
QUOTA_DAILY_LIMIT="${KOI_BOT_QUOTA_DAILY_LIMIT:-100}"
QUOTA_MODERATE_AT="${KOI_BOT_QUOTA_MODERATE_AT:-50}"
QUOTA_CONSERVE_AT="${KOI_BOT_QUOTA_CONSERVE_AT:-70}"
QUOTA_CRITICAL_AT="${KOI_BOT_QUOTA_CRITICAL_AT:-85}"
QUOTA_RESERVE_SLOTS="${KOI_BOT_QUOTA_RESERVE_SLOTS:-4}"
QUOTA_SYNC_S="${KOI_BOT_QUOTA_SYNC_S:-300}"
DRAW_RUNNER="$BOT_HOME/koi_draw_policy.py"
PYTHON_PIN_FILE="$BOT_HOME/python-bin"
WORK_TMP=""
cleanup() { if [ -n "$WORK_TMP" ]; then rm -rf "$WORK_TMP"; fi; }
trap cleanup EXIT

# lichess-bot requires Python 3.11+.  Resolve the interpreter once, remember it
# so a venv rebuild keeps using it, and override with KOI_BOT_PYTHON.
bot_python() {
    if [ -f "$PYTHON_PIN_FILE" ]; then
        tr -d '[:space:]' < "$PYTHON_PIN_FILE"
    elif [ -n "${KOI_BOT_PYTHON:-}" ]; then
        printf '%s' "$KOI_BOT_PYTHON"
    else
        printf '%s' "python3"
    fi
}

log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
die() { log "error: $*" >&2; exit 1; }

ensure_dirs() {
    mkdir -p "$BOT_HOME" "$ENGINE_DIR" "$LOG_DIR"
}

latest_tag() {
    curl -fsSL -H 'Accept: application/vnd.github+json' \
        "https://api.github.com/repos/$REPO/releases/latest" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])'
}

asset_field() {
    local field="$1" pattern="$2" json="$3"
    printf '%s' "$json" | FIELD="$field" PATTERN="$pattern" python3 -c '
import json, os, sys
field = os.environ["FIELD"]
pattern = os.environ["PATTERN"]
want_sidecar = pattern.endswith(".sha256")
for asset in json.load(sys.stdin).get("assets", []):
    name = asset["name"]
    is_sidecar = name.endswith(".sha256")
    if pattern in name and is_sidecar == want_sidecar:
        if field == "url":
            print(asset["browser_download_url"])
        else:
            digest = asset.get("digest") or ""
            if digest.startswith("sha256:"):
                digest = digest[len("sha256:"):]
            if digest:
                print(digest.lower())
        break
'
}

asset_url() {
    asset_field url "$1" "$2"
}

asset_digest() {
    asset_field digest "$1" "$2"
}

verify_sha256() {
    local file="$1" expected="$2" label="$3" actual
    expected="$(printf '%s' "$expected" | tr '[:upper:]' '[:lower:]')"
    actual="$(shasum -a 256 "$file" | awk '{print tolower($1)}')"
    [ -n "$expected" ] && [ "$expected" = "$actual" ] ||
        die "checksum verification failed for $label (expected $expected, got $actual)"
}

installed_version() {
    if [ -f "$VERSION_FILE" ]; then cat "$VERSION_FILE"; else echo "none"; fi
}

# True when $1 is strictly newer than $2 (version numbers, "v" tolerated).
is_newer() {
    local newest="$1" current="$2"
    [ "$newest" = "$current" ] && return 1
    [ "$current" = "none" ] && return 0
    [ "$(printf '%s\n%s\n' "$current" "$newest" | sort -V | tail -1)" = "$newest" ]
}

write_config() {
    [ -f "$TOKEN_FILE" ] || die "no token: run '$0 install --token <lichess-token>'"
    local token
    token="$(tr -d '[:space:]' < "$TOKEN_FILE")"
    [ -n "$token" ] || die "the token file is empty: $TOKEN_FILE"
    local net_option=""
    if [ -f "$NET" ]; then
        net_option="    EvalFile: \"$NET\""
    fi
    # Only advertise the newer options when the installed engine supports them:
    # lichess-bot refuses to start when the config names an option the engine
    # does not list, so probe the UCI handshake first.
    local extra_uci=""
    local engine_handshake=""
    if [ -x "$ENGINE" ]; then
        engine_handshake="$(printf 'uci\nquit\n' | "$ENGINE" 2>/dev/null || true)"
    fi
    # The greeting names the deployed build: prefer the engine's UCI build
    # line (new builds), then the release package's source_commit.
    local engine_commit=""
    if [ -n "$engine_handshake" ]; then
        engine_commit="$(printf '%s\n' "$engine_handshake" | sed -n 's/^info string build //p' | head -n 1)"
    fi
    if [ -z "$engine_commit" ] && [ -f "$ENGINE_DIR/package.json" ]; then
        engine_commit="$(sed -n 's/.*"source_commit": "\([0-9a-f]*\)".*/\1/p' "$ENGINE_DIR/package.json" | head -n 1 | cut -c1-12)"
    fi
    [ -n "$engine_commit" ] || engine_commit="unknown"
    if printf '%s' "$engine_handshake" | grep -q 'option name Contempt'; then
        extra_uci="    Contempt: 50"
        if printf '%s' "$engine_handshake" | grep -q 'option name Dynamic Overhead'; then
            extra_uci="$extra_uci
    Dynamic Overhead: true"
        fi
    fi
    if printf '%s' "$engine_handshake" | grep -q 'option name Move Overhead'; then
        if [ -n "$extra_uci" ]; then
            extra_uci="$extra_uci
    Move Overhead: 250"
        else
            extra_uci="    Move Overhead: 250"
        fi
    fi
    local rating_diff_yaml="$MATCHMAKING_RATING_DIFF"
    case "$rating_diff_yaml" in
        ""|none|None|NONE|null|Null|NULL) rating_diff_yaml="null" ;;
    esac
    local reserved_humans="$HUMAN_RESERVED_SLOTS"
    if [ -z "${KOI_BOT_HUMAN_SLOTS:-}" ]; then
        if [ "$CONCURRENCY" -le 1 ]; then
            reserved_humans=0
        elif [ "$reserved_humans" -ge "$CONCURRENCY" ]; then
            reserved_humans=$((CONCURRENCY - 1))
        fi
    elif [ "$reserved_humans" -gt "$CONCURRENCY" ]; then
        reserved_humans="$CONCURRENCY"
    fi
    umask 077
    cat > "$CONFIG" <<YAML
# Generated by tools/bot/koi-bot.sh — edits are overwritten on install/update.
token: "$token"
url: "https://lichess.org/"

engine:
  dir: "$ENGINE_DIR"
  name: "koi"
  protocol: "uci"
  ponder: true
  working_dir: "$ENGINE_DIR"
  silence_stderr: false
  draw_or_resign:
    resign_enabled: false
    offer_draw_enabled: $OFFER_DRAW
    offer_draw_score: 0
    offer_draw_for_egtb_zero: true
    offer_draw_moves: $OFFER_DRAW_MOVES
    offer_draw_pieces: $OFFER_DRAW_PIECES
  uci_options:
    Threads: $THREADS
    Hash: $HASH_MB
    UCI_ShowWDL: true
    # Play for wins: a draw scores -50 cp for Koi, so it only accepts a draw
    # when every alternative is worse.  Overhead follows the time control.
$extra_uci
$net_option

abort_time: 30
# 300 ms covers Lichess API/HTTP round-trip jitter alongside Koi's learned
# overhead and Move Overhead floor without draining 1+0/1+1 increments.
move_overhead: 300
quit_after_all_games_finish: true
pgn_directory: "$BOT_HOME/games"

challenge:
  concurrency: $CONCURRENCY
  games_reserved_for_humans: $reserved_humans
  sort_by: "best"
  preference: "$CHALLENGE_PREFERENCE"
  accept_bot: true
  only_bot: false
  min_rating: 0
  max_rating: 4000
  rating_difference: null
  max_increment: 180
  min_increment: 0
  max_base: 10800
  min_base: 0
  bullet_requires_increment: false
  variants:
    - standard
  time_controls:
    # All standard real-time Lichess pools (excluding variants and correspondence;
    # Lichess does not allow bots to play ultraBullet).
    - bullet
    - blitz
    - rapid
    - classical
  modes:
    - casual
    - rated

greeting:
  hello: "Hello! I'm Koi engine commit $engine_commit. Github repo in my profile. Type !help for available commands."
  goodbye: "Good game!"

matchmaking:
  allow_matchmaking: $MATCHMAKING
  allow_during_games: $ALLOW_DURING_GAMES
  challenge_variant: "random"
  challenge_timeout: $MATCHMAKING_TIMEOUT
  # Default matchmaking pool (blitz); overrides below cover bullet, rapid, and classical.
  challenge_initial_time:
    - 180
    - 300
  challenge_increment:
    - 0
    - 2
    - 3
  opponent_min_rating: $MATCHMAKING_MIN_RATING
  opponent_max_rating: $MATCHMAKING_MAX_RATING
  opponent_rating_difference: $rating_diff_yaml
  rating_preference: "$MATCHMAKING_RATING_PREF"
  challenge_mode: "rated"
  challenge_filter: "fine"
  include_challenge_block_list: false
  overrides:
    bullet:
      challenge_initial_time:
        - 60
        - 120
      challenge_increment:
        - 0
        - 1
    rapid:
      challenge_initial_time:
        - 600
        - 900
      challenge_increment:
        - 0
        - 5
        - 10
    classical:
      challenge_initial_time:
        - 1800
      challenge_increment:
        - 0
        - 15
        - 20
YAML
    chmod 600 "$CONFIG"
}

install_upstream() {
    ensure_dirs
    if [ -d "$CLONE/.git" ]; then
        git -C "$CLONE" pull --ff-only --quiet
    else
        git clone --depth 1 --quiet "$UPSTREAM" "$CLONE"
    fi
    if [ ! -d "$CLONE/.venv" ]; then
        local python resolved_python version
        python="$(bot_python)"
        resolved_python="$(command -v "$python" 2>/dev/null || true)"
        if [ -n "$resolved_python" ]; then
            python="$resolved_python"
        fi
        [ -x "$python" ] || die "python interpreter not found: $python"
        version="$("$python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
        "$python" -c 'import sys; sys.exit(0 if tuple(map(int, sys.argv[1].split("."))) >= (3, 11) else 1)' \
            "$version" || die "lichess-bot needs Python 3.11 or newer; $python is $version"
        "$python" -m venv "$CLONE/.venv"
        printf '%s' "$python" > "$PYTHON_PIN_FILE"
        log "venv created with $python ($version)"
    fi
    "$CLONE/.venv/bin/pip" install --quiet --upgrade pip
    "$CLONE/.venv/bin/pip" install --quiet -r "$CLONE/requirements.txt"
    log "lichess-bot ready at $CLONE ($(git -C "$CLONE" rev-parse --short HEAD))"
}

install_engine() {
    local json tag url sidecar digest tmp
    json="$(curl -fsSL -H 'Accept: application/vnd.github+json' \
        "https://api.github.com/repos/$REPO/releases/latest")"
    tag="$(printf '%s' "$json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])')"
    url="$(asset_url "macos-arm64.tar.gz" "$json")"
    sidecar="$(asset_url "macos-arm64.tar.gz.sha256" "$json")"
    digest="$(asset_digest "macos-arm64.tar.gz" "$json")"
    [ -n "$url" ] || die "release $tag has no macOS arm64 package"

    if [ "$tag" = "$(installed_version)" ] && [ "${FORCE:-0}" != "1" ]; then
        log "engine already at $tag"
        return 1
    fi

    ensure_dirs
    tmp="$(mktemp -d "$ENGINE_DIR/.install.XXXXXX")"
    WORK_TMP="$tmp"
    curl -fsSL -o "$tmp/package.tar.gz" "$url"
    if [ -n "$sidecar" ]; then
        curl -fsSL -o "$tmp/package.tar.gz.sha256" "$sidecar"
        local expected
        expected="$(awk 'NR==1 {print $1}' "$tmp/package.tar.gz.sha256")"
        verify_sha256 "$tmp/package.tar.gz" "$expected" "$tag"
    elif [ -n "$digest" ]; then
        verify_sha256 "$tmp/package.tar.gz" "$digest" "$tag"
    fi

    local tar_entries stage_dir="$tmp/stage"
    mkdir -p "$stage_dir"
    tar_entries="$(tar -tzf "$tmp/package.tar.gz")"
    tar -xzf "$tmp/package.tar.gz" -C "$stage_dir"
    if [ ! -f "$stage_dir/koi" ] && [ -f "$stage_dir/koi-engine" ]; then
        mv "$stage_dir/koi-engine" "$stage_dir/koi"
    fi
    [ -f "$stage_dir/koi" ] || die "release $tag archive did not contain a koi executable"
    chmod +x "$stage_dir/koi"

    local net_url net_digest staged_net="" installed_net=""
    net_url="$(asset_url ".nnue" "$json")"
    net_digest="$(asset_digest ".nnue" "$json")"
    if [ -n "$net_url" ]; then
        curl -fsSL -o "$tmp/net.nnue" "$net_url"
        if [ -n "$net_digest" ]; then
            verify_sha256 "$tmp/net.nnue" "$net_digest" "$tag (.nnue)"
        fi
        staged_net="$tmp/net.nnue"
    elif printf '%s\n' "$tar_entries" | grep -Eq '^(\./)?koi\.nnue$' && [ -f "$stage_dir/koi.nnue" ]; then
        staged_net="$stage_dir/koi.nnue"
    elif printf '%s\n' "$tar_entries" | grep -Eq '^(\./)?nnue/koi\.nnue$' && [ -f "$stage_dir/nnue/koi.nnue" ]; then
        staged_net="$stage_dir/nnue/koi.nnue"
    fi

    # Verify the staged payload before touching the live engine directory.
    if [ -n "$staged_net" ] && [ -x "$stage_dir/koi" ] && "$stage_dir/koi" --help 2>/dev/null | grep -q 'nnue \[path\]'; then
        "$stage_dir/koi" nnue "$staged_net" >/dev/null ||
            die "NNUE payload checksum verification failed for $staged_net"
    fi

    if [ "${FORCE:-0}" != "1" ] && bot_is_playing; then
        log "update: a game started during download; deferring installation of $tag"
        return 1
    fi

    # Atomic rename on the same filesystem keeps any running engine process on
    # its original inode instead of overwriting it in place.
    mv -f "$stage_dir/koi" "$ENGINE"
    if [ -n "$staged_net" ]; then
        mv -f "$staged_net" "$NET"
        installed_net="$NET"
    fi
    local item base
    for item in "$stage_dir"/*; do
        [ -e "$item" ] || continue
        base="$(basename "$item")"
        case "$base" in
            koi|koi.nnue|nnue) continue ;;
        esac
        if [ -d "$item" ]; then
            rm -rf "$ENGINE_DIR/$base"
        fi
        mv -f "$item" "$ENGINE_DIR/$base"
    done

    printf '%s' "$tag" > "$tmp/VERSION"
    mv -f "$tmp/VERSION" "$VERSION_FILE"
    log "installed engine $tag${installed_net:+ with $(basename "$NET")}"
    return 0
}

bot_loaded() {
    launchctl print "gui/$UID/$LABEL" >/dev/null 2>&1
}

bot_pid() {
    if [ -f "$PID_FILE" ]; then
        local pid
        pid="$(cat "$PID_FILE")"
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then printf '%s' "$pid"; fi
    fi
}

resolve_draw_runner() {
    if [ -f "$DRAW_RUNNER" ]; then
        printf '%s' "$DRAW_RUNNER"
        return 0
    fi
    local sibling_dir sibling_runner
    sibling_dir="$(cd "$(dirname "$0")" && pwd)"
    sibling_runner="$sibling_dir/koi_draw_policy.py"
    if [ -f "$sibling_runner" ]; then
        cp -f "$sibling_runner" "$DRAW_RUNNER"
        chmod 755 "$DRAW_RUNNER"
        printf '%s' "$DRAW_RUNNER"
        return 0
    fi
    return 1
}

run_foreground() {
    # launchd runs this path; opening the status window here survives the ssh
    # session that may have kicked the service, and the window shows immediately.
    show_status_window
    [ -f "$CONFIG" ] || die "no config: run '$0 install --token <token>' first"
    mkdir -p "$ACTIVE_ENGINES_DIR"
    local runner=""
    runner="$(resolve_draw_runner || true)"
    cd "$CLONE"
    if [ -n "$runner" ]; then
        export KOI_BOT_ENABLE_DRAW_HOOK=1
        export KOI_BOT_LICHESS_DIR="$CLONE"
        export KOI_BOT_DYNAMIC_RESOURCES="$DYNAMIC_RESOURCES"
        export KOI_BOT_SOLO_THREADS="$SOLO_THREADS"
        export KOI_BOT_SOLO_HASH="$SOLO_HASH_MB"
        export KOI_BOT_CONCURRENT_THREADS="$TWO_GAME_THREADS"
        export KOI_BOT_CONCURRENT_HASH="$TWO_GAME_HASH_MB"
        export KOI_BOT_QUAD_THREADS="$QUAD_THREADS"
        export KOI_BOT_QUAD_HASH="$QUAD_HASH_MB"
        export KOI_BOT_HUMAN_LIGHT_MODE="$HUMAN_LIGHT_MODE"
        export KOI_BOT_HUMAN_THREADS="$HUMAN_THREADS"
        export KOI_BOT_HUMAN_HASH="$HUMAN_HASH_MB"
        export KOI_BOT_HUMAN_PONDER="$HUMAN_PONDER"
        export KOI_BOT_HUMAN_NICE="$HUMAN_NICE"
        export KOI_BOT_TOURNAMENT_THREADS="$TOURNAMENT_THREADS"
        export KOI_BOT_TOURNAMENT_HASH="$TOURNAMENT_HASH_MB"
        export KOI_BOT_TOURNAMENT_YIELD_THREADS="$TOURNAMENT_YIELD_THREADS"
        export KOI_BOT_TOURNAMENT_YIELD_HASH="$TOURNAMENT_YIELD_HASH_MB"
        export KOI_BOT_TOURNAMENT_YIELD_NICE="$TOURNAMENT_YIELD_NICE"
        export KOI_BOT_DYNAMIC_CONTEMPT="$DYNAMIC_CONTEMPT"
        export KOI_BOT_DURING_GAME_WAIT_S="$DURING_GAME_WAIT_S"
        export KOI_BOT_ACTIVE_ENGINES_DIR="$ACTIVE_ENGINES_DIR"
        export KOI_BOT_TOURNAMENT_STATE_FILE="$TOURNAMENT_STATE_FILE"
        export KOI_BOT_TOURNAMENTS="$TOURNAMENTS"
        export KOI_BOT_TOURNAMENT_TEAMS="$TOURNAMENT_TEAMS"
        export KOI_BOT_AUTO_JOIN_TEAMS="$AUTO_JOIN_TEAMS"
        export KOI_BOT_TOURNAMENT_SWISS="$TOURNAMENT_SWISS"
        export KOI_BOT_TOURNAMENT_JOIN_HORIZON_S="$TOURNAMENT_JOIN_HORIZON_S"
        export KOI_BOT_TOURNAMENT_POLL_S="$TOURNAMENT_POLL_S"
        export KOI_BOT_TOURNAMENT_PAIR_S="$TOURNAMENT_PAIR_S"
        export KOI_BOT_TOURNAMENT_PREP_S="$TOURNAMENT_PREP_S"
        export KOI_BOT_TOURNAMENT_DRAIN_S="$TOURNAMENT_DRAIN_S"
        export KOI_BOT_TOURNAMENT_EXCLUSIVE_BOTS="$TOURNAMENT_EXCLUSIVE_BOTS"
        export KOI_BOT_QUOTA_PACING="$QUOTA_PACING"
        export KOI_BOT_QUOTA_DAILY_LIMIT="$QUOTA_DAILY_LIMIT"
        export KOI_BOT_QUOTA_MODERATE_AT="$QUOTA_MODERATE_AT"
        export KOI_BOT_QUOTA_CONSERVE_AT="$QUOTA_CONSERVE_AT"
        export KOI_BOT_QUOTA_CRITICAL_AT="$QUOTA_CRITICAL_AT"
        export KOI_BOT_QUOTA_RESERVE_SLOTS="$QUOTA_RESERVE_SLOTS"
        export KOI_BOT_QUOTA_SYNC_S="$QUOTA_SYNC_S"
        exec "$CLONE/.venv/bin/python" "$runner" --config "$CONFIG"
    fi
    exec "$CLONE/.venv/bin/python" lichess-bot.py --config "$CONFIG"
}

cmd_install() {
    local token=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --token) shift; token="${1:-}" ;;
            *) die "unknown install option: $1" ;;
        esac
        shift
    done
    ensure_dirs
    if [ -n "$token" ]; then
        umask 077
        printf '%s' "$token" > "$TOKEN_FILE"
        chmod 600 "$TOKEN_FILE"
    fi
    install_upstream
    resolve_draw_runner >/dev/null || true
    FORCE=0 install_engine || true
    write_config
    log "installed: engine $(installed_version), config $CONFIG"
    [ -f "$TOKEN_FILE" ] || log "next: put a lichess OAuth token in $TOKEN_FILE (chmod 600), then '$0 start'"
}

cmd_update() {
    FORCE=0
    while [ $# -gt 0 ]; do
        case "$1" in
            --force) FORCE=1 ;;
            *) die "unknown update option: $1" ;;
        esac
        shift
    done
    ensure_dirs
    if [ "$FORCE" != "1" ]; then
        if [ -f "$SPRT_HOLD_FILE" ]; then
            log "update: SPRT mode is ON ($(cat "$SPRT_HOLD_FILE" 2>/dev/null || echo active)); deferring update"
            return 0
        fi
        if bot_is_playing; then
            log "update: a game is in progress; deferring update until the next check"
            return 0
        fi
    fi
    local tag before changed=1
    before="$(installed_version)"
    tag="$(latest_tag)"
    if [ "$tag" = "$before" ] && [ "$FORCE" != "1" ]; then
        log "up to date at $tag"
        return 0
    fi
    install_engine && changed=0
    if [ "$changed" = "0" ]; then
        write_config
        if bot_loaded || [ -n "$(bot_processes)" ]; then
            if [ "$FORCE" != "1" ] && bot_is_playing; then
                log "update: a game started before restart; deferring bot restart until the next check"
            else
                log "restarting the bot on $tag"
                cmd_restart
            fi
        fi
    fi
    log "engine $(installed_version) (was $before)" >> "$UPDATE_LOG"
}

# --- Desktop status window --------------------------------------------------
# While the bot is online a Terminal window titled "LICHESS BOT RUNNING" shows
# the live state; when the bot goes offline the window prints OFFLINE and closes
# itself.  `open -a Terminal` needs no Automation permission; the generated
# .command file polls the bot process and closes the window on exit.
STATUS_WINDOW_TITLE="LICHESS BOT RUNNING"
STATUS_WINDOW_SCRIPT="$BOT_HOME/status-window.command"

write_status_window_script() {
    cat > "$STATUS_WINDOW_SCRIPT" <<'STATUS_SCRIPT'
#!/bin/bash
# Generated by koi-bot.sh: live Lichess bot status window.  Exits (and closes
# the window) when the bot process disappears.
BOT_HOME="${KOI_BOT_HOME:-$HOME/koi-bot}"
CONFIG="$BOT_HOME/config.yml"
BOT_LOG="$BOT_HOME/logs/bot.log"
BOT_ENGINE="$BOT_HOME/engines/koi"
printf '\033]0;LICHESS BOT RUNNING\007'
printf '\n\033[1;32m  LICHESS BOT RUNNING\033[0m\n\n'
printf 'engine: %s\n' "$(cat "$BOT_HOME/engines/VERSION" 2>/dev/null || echo unknown)"
printf 'config: %s\n' "$CONFIG"
printf 'log:    %s\n\n' "$BOT_LOG"
printf 'This window closes when the bot stops.\n\n'

active_game_summary() {
    [ -f "$BOT_LOG" ] || return 1
    tail -n 500 "$BOT_LOG" 2>/dev/null | awk '
        /You'\''re now connected|Welcome koi_engine/ { count = 0; ids = "" }
        /Process (Used|Queued|Freed)\. Count: [0-9]+\./ {
            line = $0
            sub(/.*Count: /, "", line)
            sub(/\..*/, "", line)
            count = line + 0
            want_ids = (count > 0)
            if (count == 0) ids = ""
            next
        }
        want_ids && /IDs:/ {
            line = $0
            sub(/.*IDs:[[:space:]]*/, "", line)
            gsub(/[{}'\'' ]/, "", line)
            if (line != "" && line != "None") ids = line
            want_ids = 0
        }
        END {
            if (count > 0) {
                if (ids != "") printf "%d (%s)", count, ids
                else printf "%d", count
                exit 0
            }
            exit 1
        }'
}

last_state=""
while pgrep -f "(lichess-bot\.py|koi_draw_policy\.py) --config $CONFIG" >/dev/null 2>&1; do
    ts="$(date '+%H:%M:%S')"
    game_info="$(active_game_summary || true)"
    if [ -n "$game_info" ] || pgrep -f "$BOT_ENGINE" >/dev/null 2>&1; then
        state="PLAYING:${game_info:-active}"
        printf '\r\033[K[%s] \033[1;33mstatus: PLAYING A GAME\033[0m%s' \
            "$ts" "${game_info:+ (games: $game_info)}"
    else
        state="IDLE"
        printf '\r\033[K[%s] \033[1;36mstatus: IDLE (awaiting challenges)\033[0m' "$ts"
    fi
    last_state="$state"
    sleep 3
done
printf '\n\n\033[1;31m  LICHESS BOT OFFLINE\033[0m\n'
sleep 2
( osascript -e 'tell application "Terminal" to close (every window whose name contains "LICHESS BOT RUNNING")' >/dev/null 2>&1 & )
sleep 1
exit 0
STATUS_SCRIPT
    chmod +x "$STATUS_WINDOW_SCRIPT"
}

show_status_window() {
    # Reuse an existing window instead of stacking duplicates.  Use pgrep, not
    # AppleScript: an Automation prompt must never block the bot lifecycle.
    if pgrep -f "$STATUS_WINDOW_SCRIPT" >/dev/null 2>&1; then
        return 0
    fi
    write_status_window_script
    log "status window: opening $STATUS_WINDOW_SCRIPT"
    if ! open -a Terminal "$STATUS_WINDOW_SCRIPT" >>"$BOT_LOG" 2>&1; then
        log "status window: open failed (the Terminal window is optional)"
    fi
}

close_status_window() {
    # Fire-and-forget: closing is cosmetic and must not delay stop/restart.
    ( osascript -e 'tell application "Terminal" to close (every window whose name contains "LICHESS BOT RUNNING")' >/dev/null 2>&1 & ) || true
}

# True while lichess-bot is inside a game: an engine subprocess is active or the
# latest Process Used/Queued/Freed count in the recent log is > 0.
bot_is_playing() {
    if pgrep -f "$ENGINE" >/dev/null 2>&1; then
        return 0
    fi
    [ -f "$BOT_LOG" ] || return 1
    tail -n 500 "$BOT_LOG" 2>/dev/null | awk '
        /You'\''re now connected|Welcome koi_engine/ { active = 0 }
        /Process (Used|Queued|Freed)\. Count: [0-9]+\./ {
            line = $0
            sub(/.*Count: /, "", line)
            sub(/\..*/, "", line)
            active = (line + 0) > 0 ? 1 : 0
        }
        END { exit active ? 0 : 1 }'
}

# Idle-aware autostart: start the bot when the Mac is idle or lightly loaded;
# when heavy work starts, pause the bot only if it is not currently playing.
cmd_autostart() {
    local ncpu load1 heavy=0
    ncpu="$(sysctl -n hw.ncpu 2>/dev/null || echo 1)"
    load1="$(sysctl -n vm.loadavg 2>/dev/null | awk '{print $2}')"
    [ -n "$load1" ] || load1=0
    if [ -f "$SPRT_HOLD_FILE" ]; then
        heavy=1
    fi
    if pgrep -f "koi-bench|ctest|ninja|cmake --build|python.*train|extract_.*fens|label_sf19|prepare_v|pipeline_|elo_estimate|uci_match|net_match|parallel_gate|bullet_train|run_nnue_gate|run_code_gate|release_verify|koi_search_tests|koi_strength_tests" >/dev/null 2>&1; then
        heavy=1
    fi
    if ! awk -v l="$load1" -v c="$ncpu" 'BEGIN { exit !(l < 0.6 * c) }'; then
        heavy=1
    fi
    if bot_loaded || [ -n "$(bot_processes)" ]; then
        if [ "$heavy" = "1" ]; then
            if bot_is_playing; then
                log "autostart: heavy work / SPRT hold active but a game is in progress; leaving the bot running until game ends"
            else
                log "autostart: heavy work / SPRT hold active and no game in progress; pausing the bot"
                cmd_stop
            fi
        fi
        return 0
    fi
    if [ -f "$SPRT_HOLD_FILE" ]; then
        log "autostart: SPRT mode is ON ($(cat "$SPRT_HOLD_FILE" 2>/dev/null || echo active)); not starting the bot"
        return 0
    fi
    if [ "$heavy" = "1" ]; then
        log "autostart: heavy work in progress (load ${load1}/${ncpu}); not starting the bot"
        return 0
    fi
    log "autostart: Mac is idle or lightly loaded (load ${load1}/${ncpu}); starting the bot"
    cmd_start
}

# Toggle SPRT match mode: while ON, autostart is suppressed and the bot is
# stopped as soon as any active game finishes (or immediately with --force).
cmd_sprt_mode() {
    local mode="${1:-toggle}" force="${2:-}"
    ensure_dirs
    if [ "$mode" = "toggle" ]; then
        if [ -f "$SPRT_HOLD_FILE" ]; then mode="off"; else mode="on"; fi
    fi
    case "$mode" in
        on|enable|1|true)
            printf '%s' "locked at $(date '+%Y-%m-%d %H:%M:%S')" > "$SPRT_HOLD_FILE"
            launchctl bootout "gui/$UID/$AUTOSTART_LABEL" >/dev/null 2>&1 || true
            log "sprt-mode: ON (autostart disabled)"
            if bot_loaded || [ -n "$(bot_processes)" ]; then
                if bot_is_playing && [ "$force" != "--force" ]; then
                    log "sprt-mode: a game is currently in progress; waiting for it to finish before stopping the bot..."
                    (
                        while bot_is_playing; do sleep 3; done
                        log "sprt-mode: active game finished; stopping the bot now"
                        "$0" stop
                    ) </dev/null >>"$AUTOSTART_LOG" 2>&1 &
                else
                    cmd_stop
                fi
            fi
            ;;
        off|disable|0|false)
            rm -f "$SPRT_HOLD_FILE"
            if [ -f "$AUTOSTART_PLIST" ]; then
                launchctl bootstrap "gui/$UID" "$AUTOSTART_PLIST" >/dev/null 2>&1 || true
            fi
            log "sprt-mode: OFF (autostart re-enabled)"
            cmd_autostart
            ;;
        status)
            if [ -f "$SPRT_HOLD_FILE" ]; then
                printf 'sprt-mode: ON (%s)\n' "$(cat "$SPRT_HOLD_FILE" 2>/dev/null || echo active)"
            else
                printf 'sprt-mode: OFF\n'
            fi
            ;;
        *)
            die "usage: $0 sprt-mode [on|off|toggle|status] [--force]"
            ;;
    esac
}

cmd_start() {
    [ -f "$CONFIG" ] || die "no config: run '$0 install --token <token>' first"
    rotate_log_if_large
    if [ -f "$PLIST" ]; then
        # launchd owns the lifecycle once the agent exists.  Kill any instance
        # started by hand first so the bot never runs twice.
        kill_stray_bots
        launchctl bootout "gui/$UID/$LABEL" >/dev/null 2>&1 || true
        launchctl bootstrap "gui/$UID" "$PLIST" >/dev/null 2>&1 || true
        launchctl kickstart -k "gui/$UID/$LABEL" >/dev/null 2>&1 || true
        log "bot started (launchd)"
        show_status_window
        return 0
    fi
    if bot_loaded; then
        launchctl kickstart "gui/$UID/$LABEL" >/dev/null 2>&1 || true
        log "bot started (launchd)"
        show_status_window
        return 0
    fi
    if [ -n "$(bot_processes)" ]; then
        log "bot already running (pid(s) $(bot_processes | tr '\n' ' '))"
        return 0
    fi
    : > "$BOT_LOG"
    mkdir -p "$ACTIVE_ENGINES_DIR"
    local runner=""
    runner="$(resolve_draw_runner || true)"
    # `cd` in this shell (not a subshell) so `$!` is lichess-bot's own pid.
    cd "$CLONE" || die "missing clone: $CLONE"
    if [ -n "$runner" ]; then
        KOI_BOT_ENABLE_DRAW_HOOK=1 KOI_BOT_LICHESS_DIR="$CLONE" \
            KOI_BOT_DYNAMIC_RESOURCES="$DYNAMIC_RESOURCES" \
            KOI_BOT_SOLO_THREADS="$SOLO_THREADS" \
            KOI_BOT_SOLO_HASH="$SOLO_HASH_MB" \
            KOI_BOT_CONCURRENT_THREADS="$TWO_GAME_THREADS" \
            KOI_BOT_CONCURRENT_HASH="$TWO_GAME_HASH_MB" \
            KOI_BOT_QUAD_THREADS="$QUAD_THREADS" \
            KOI_BOT_QUAD_HASH="$QUAD_HASH_MB" \
            KOI_BOT_HUMAN_LIGHT_MODE="$HUMAN_LIGHT_MODE" \
            KOI_BOT_HUMAN_THREADS="$HUMAN_THREADS" \
            KOI_BOT_HUMAN_HASH="$HUMAN_HASH_MB" \
            KOI_BOT_HUMAN_PONDER="$HUMAN_PONDER" \
            KOI_BOT_HUMAN_NICE="$HUMAN_NICE" \
            KOI_BOT_TOURNAMENT_THREADS="$TOURNAMENT_THREADS" \
            KOI_BOT_TOURNAMENT_HASH="$TOURNAMENT_HASH_MB" \
            KOI_BOT_TOURNAMENT_YIELD_THREADS="$TOURNAMENT_YIELD_THREADS" \
            KOI_BOT_TOURNAMENT_YIELD_HASH="$TOURNAMENT_YIELD_HASH_MB" \
            KOI_BOT_TOURNAMENT_YIELD_NICE="$TOURNAMENT_YIELD_NICE" \
            KOI_BOT_DYNAMIC_CONTEMPT="$DYNAMIC_CONTEMPT" \
            KOI_BOT_DURING_GAME_WAIT_S="$DURING_GAME_WAIT_S" \
            KOI_BOT_ACTIVE_ENGINES_DIR="$ACTIVE_ENGINES_DIR" \
            KOI_BOT_TOURNAMENT_STATE_FILE="$TOURNAMENT_STATE_FILE" \
            KOI_BOT_TOURNAMENTS="$TOURNAMENTS" \
            KOI_BOT_TOURNAMENT_TEAMS="$TOURNAMENT_TEAMS" \
            KOI_BOT_AUTO_JOIN_TEAMS="$AUTO_JOIN_TEAMS" \
            KOI_BOT_TOURNAMENT_SWISS="$TOURNAMENT_SWISS" \
            KOI_BOT_TOURNAMENT_JOIN_HORIZON_S="$TOURNAMENT_JOIN_HORIZON_S" \
            KOI_BOT_TOURNAMENT_POLL_S="$TOURNAMENT_POLL_S" \
            KOI_BOT_TOURNAMENT_PAIR_S="$TOURNAMENT_PAIR_S" \
            KOI_BOT_TOURNAMENT_PREP_S="$TOURNAMENT_PREP_S" \
            KOI_BOT_TOURNAMENT_DRAIN_S="$TOURNAMENT_DRAIN_S" \
            KOI_BOT_TOURNAMENT_EXCLUSIVE_BOTS="$TOURNAMENT_EXCLUSIVE_BOTS" \
            KOI_BOT_QUOTA_PACING="$QUOTA_PACING" \
            KOI_BOT_QUOTA_DAILY_LIMIT="$QUOTA_DAILY_LIMIT" \
            KOI_BOT_QUOTA_MODERATE_AT="$QUOTA_MODERATE_AT" \
            KOI_BOT_QUOTA_CONSERVE_AT="$QUOTA_CONSERVE_AT" \
            KOI_BOT_QUOTA_CRITICAL_AT="$QUOTA_CRITICAL_AT" \
            KOI_BOT_QUOTA_RESERVE_SLOTS="$QUOTA_RESERVE_SLOTS" \
            KOI_BOT_QUOTA_SYNC_S="$QUOTA_SYNC_S" \
            nohup "$CLONE/.venv/bin/python" "$runner" --config "$CONFIG" \
            >> "$BOT_LOG" 2>&1 &
    else
        nohup "$CLONE/.venv/bin/python" lichess-bot.py --config "$CONFIG" \
            >> "$BOT_LOG" 2>&1 &
    fi
    local pid=$!
    cd "$OLDPWD" || true
    printf '%s' "$pid" > "$PID_FILE"
    sleep 2
    kill -0 "$pid" 2>/dev/null || die "the bot exited immediately; see $BOT_LOG"
    log "bot started (pid $pid, log $BOT_LOG)"
    show_status_window
}

# Every process running this bot's config, whether or not the pidfile matches.
bot_processes() {
    pgrep -f "(lichess-bot\.py|koi_draw_policy\.py) --config $CONFIG" 2>/dev/null || true
}

# lichess-bot runs its engines through a multiprocessing pool; those workers
# survive a hard-killed parent and then spam the log with tracebacks, so any
# orphan belonging to this venv is cleaned up with the bot.
kill_orphan_workers() {
    local pids p signalled=0
    pids="$(pgrep -f 'multiprocessing' 2>/dev/null || true)"
    [ -n "$pids" ] || return 0
    for p in $pids; do
        if ps -o command= -p "$p" 2>/dev/null | grep -q "$CLONE/.venv"; then
            if kill -TERM "$p" 2>/dev/null; then
                signalled=1
            fi
        fi
    done
    [ "$signalled" = "1" ] || return 0
    sleep 1
    for p in $(pgrep -f 'multiprocessing' 2>/dev/null || true); do
        if ps -o command= -p "$p" 2>/dev/null | grep -q "$CLONE/.venv"; then
            kill -KILL "$p" 2>/dev/null || true
        fi
    done
}

# launchd owns the log file handle, so rotate before the next spawn, never from
# inside the running bot.
rotate_log_if_large() {
    [ -f "$BOT_LOG" ] || return 0
    local size
    size="$(wc -c < "$BOT_LOG" | tr -d ' ')"
    if [ "${size:-0}" -gt 20000000 ]; then
        mv -f "$BOT_LOG" "$BOT_LOG.1"
        : > "$BOT_LOG"
        log "rotated bot.log (${size} bytes)"
    fi
}

# Terminate bot processes started outside launchd (graceful, then hard).
kill_stray_bots() {
    local pids p
    pids="$(bot_processes)"
    kill_orphan_workers
    [ -n "$pids" ] || return 0
    for p in $pids; do kill -TERM "$p" 2>/dev/null || true; done
    for _ in $(seq 1 20); do
        [ -z "$(bot_processes)" ] && break
        sleep 1
    done
    for p in $(bot_processes); do kill -KILL "$p" 2>/dev/null || true; done
    rm -f "$PID_FILE"
}

cmd_stop() {
    close_status_window
    local pid pids p was_loaded=0
    if bot_loaded; then
        was_loaded=1
        launchctl bootout "gui/$UID/$LABEL" >/dev/null 2>&1 || true
    fi
    # Also clear anything started by hand, so "stopped" always means stopped.
    pid="$(bot_pid)"
    pids="$(bot_processes)"
    if [ -z "$pid" ] && [ -z "$pids" ]; then
        kill_orphan_workers
        rm -f "$PID_FILE"
        if [ "$was_loaded" = "1" ]; then
            log "bot stopped (launchd)"
        else
            log "bot is not running"
        fi
        return 0
    fi
    [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null || true
    for p in $pids; do kill -TERM "$p" 2>/dev/null || true; done
    for _ in $(seq 1 30); do
        [ -z "$(bot_processes)" ] && break
        sleep 1
    done
    for p in $(bot_processes); do kill -KILL "$p" 2>/dev/null || true; done
    kill_orphan_workers
    if [ -n "$(bot_processes)" ]; then
        log "bot processes survived the grace period: $(bot_processes | tr '\n' ' ')"
    else
        log "bot stopped${pid:+ (pid $pid)}"
    fi
    rm -f "$PID_FILE"
}

cmd_restart() {
    cmd_stop
    cmd_start
}

cmd_status() {
    printf 'engine:   %s (%s)\n' "$(installed_version)" "$ENGINE"
    if [ -f "$NET" ]; then printf 'net:      %s\n' "$NET"; else printf 'net:      missing\n'; fi
    if [ -f "$SPRT_HOLD_FILE" ]; then
        printf 'sprt-mode: ON (%s)\n' "$(cat "$SPRT_HOLD_FILE" 2>/dev/null || echo active)"
    else
        printf 'sprt-mode: OFF\n'
    fi
    if bot_loaded; then
        printf 'service:  launchd %s\n' "$LABEL"
        printf 'autostart: %s (idle-only, every 120 s)\n' "$AUTOSTART_LABEL"
        if bot_is_playing; then
            printf 'game:     playing\n'
        else
            printf 'game:     idle (awaiting challenges)\n'
        fi
    elif [ -n "$(bot_processes)" ]; then
        printf 'service:  running, pid(s) %s\n' "$(bot_processes | tr '\n' ' ')"
        if bot_is_playing; then
            printf 'game:     playing\n'
        else
            printf 'game:     idle (awaiting challenges)\n'
        fi
    else
        printf 'service:  stopped\n'
    fi
    printf 'window:   %s\n' "$STATUS_WINDOW_TITLE"
    if [ -f "$BOT_LOG" ]; then
        printf -- '--- last log lines ---\n'
        tail -n 5 "$BOT_LOG"
    fi
    return 0
}

cmd_logs() {
    local count="${1:-40}"
    [ -f "$BOT_LOG" ] || die "no log yet at $BOT_LOG"
    tail -n "$count" "$BOT_LOG"
}

run_koi_cli() {
    local runner=""
    runner="$(resolve_draw_runner || true)"
    [ -n "$runner" ] || die "missing koi_draw_policy.py next to $0 or in $BOT_HOME"
    local py="$CLONE/.venv/bin/python"
    if [ ! -x "$py" ]; then
        py="$(bot_python)"
    fi
    KOI_BOT_TOKEN_FILE="$TOKEN_FILE" \
        KOI_BOT_TOURNAMENTS="$TOURNAMENTS" \
        KOI_BOT_TOURNAMENT_TEAMS="$TOURNAMENT_TEAMS" \
        KOI_BOT_AUTO_JOIN_TEAMS="$AUTO_JOIN_TEAMS" \
        KOI_BOT_TOURNAMENT_SWISS="$TOURNAMENT_SWISS" \
        KOI_BOT_DYNAMIC_RESOURCES="$DYNAMIC_RESOURCES" \
        KOI_BOT_SOLO_THREADS="$SOLO_THREADS" \
        KOI_BOT_SOLO_HASH="$SOLO_HASH_MB" \
        KOI_BOT_CONCURRENT_THREADS="$TWO_GAME_THREADS" \
        KOI_BOT_CONCURRENT_HASH="$TWO_GAME_HASH_MB" \
        KOI_BOT_QUAD_THREADS="$QUAD_THREADS" \
        KOI_BOT_QUAD_HASH="$QUAD_HASH_MB" \
        KOI_BOT_HUMAN_LIGHT_MODE="$HUMAN_LIGHT_MODE" \
        KOI_BOT_HUMAN_THREADS="$HUMAN_THREADS" \
        KOI_BOT_HUMAN_HASH="$HUMAN_HASH_MB" \
        KOI_BOT_HUMAN_PONDER="$HUMAN_PONDER" \
        KOI_BOT_HUMAN_NICE="$HUMAN_NICE" \
        KOI_BOT_TOURNAMENT_THREADS="$TOURNAMENT_THREADS" \
        KOI_BOT_TOURNAMENT_HASH="$TOURNAMENT_HASH_MB" \
        KOI_BOT_TOURNAMENT_YIELD_THREADS="$TOURNAMENT_YIELD_THREADS" \
        KOI_BOT_TOURNAMENT_YIELD_HASH="$TOURNAMENT_YIELD_HASH_MB" \
        KOI_BOT_TOURNAMENT_YIELD_NICE="$TOURNAMENT_YIELD_NICE" \
        KOI_BOT_DYNAMIC_CONTEMPT="$DYNAMIC_CONTEMPT" \
        KOI_BOT_TOURNAMENT_STATE_FILE="$TOURNAMENT_STATE_FILE" \
        KOI_BOT_TOURNAMENT_JOIN_HORIZON_S="$TOURNAMENT_JOIN_HORIZON_S" \
        KOI_BOT_TOURNAMENT_POLL_S="$TOURNAMENT_POLL_S" \
        KOI_BOT_TOURNAMENT_PAIR_S="$TOURNAMENT_PAIR_S" \
        KOI_BOT_TOURNAMENT_PREP_S="$TOURNAMENT_PREP_S" \
        KOI_BOT_TOURNAMENT_DRAIN_S="$TOURNAMENT_DRAIN_S" \
        KOI_BOT_TOURNAMENT_EXCLUSIVE_BOTS="$TOURNAMENT_EXCLUSIVE_BOTS" \
        KOI_BOT_QUOTA_PACING="$QUOTA_PACING" \
        KOI_BOT_QUOTA_DAILY_LIMIT="$QUOTA_DAILY_LIMIT" \
        KOI_BOT_QUOTA_MODERATE_AT="$QUOTA_MODERATE_AT" \
        KOI_BOT_QUOTA_CONSERVE_AT="$QUOTA_CONSERVE_AT" \
        KOI_BOT_QUOTA_CRITICAL_AT="$QUOTA_CRITICAL_AT" \
        KOI_BOT_QUOTA_RESERVE_SLOTS="$QUOTA_RESERVE_SLOTS" \
        KOI_BOT_QUOTA_SYNC_S="$QUOTA_SYNC_S" \
        "$py" "$runner" --koi-cli "$@"
}

cmd_set_token() {
    local token="${1:-}"
    [ -n "$token" ] || die "usage: $0 set-token <lichess-oauth-token>"
    ensure_dirs
    umask 077
    printf '%s' "$token" > "$TOKEN_FILE"
    chmod 600 "$TOKEN_FILE"
    write_config
    log "updated token in $TOKEN_FILE and rewrote $CONFIG"
    run_koi_cli check-token || true
}

cmd_install_launchd() {
    [ -f "$CONFIG" ] || die "run '$0 install --token <token>' first"
    mkdir -p "$HOME/Library/LaunchAgents"
    cat > "$PLIST" <<PLIST_XML
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$BOT_HOME/koi-bot.sh</string>
        <string>run</string>
    </array>
    <key>WorkingDirectory</key><string>$CLONE</string>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
    <key>StandardOutPath</key><string>$BOT_LOG</string>
    <key>StandardErrorPath</key><string>$BOT_LOG</string>
</dict>
</plist>
PLIST_XML
    cat > "$UPDATE_PLIST" <<PLIST_XML
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$UPDATE_LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$BOT_HOME/koi-bot.sh</string>
        <string>update</string>
    </array>
    <key>StartInterval</key><integer>3600</integer>
    <key>RunAtLoad</key><false/>
    <key>StandardOutPath</key><string>$UPDATE_LOG</string>
    <key>StandardErrorPath</key><string>$UPDATE_LOG</string>
</dict>
</plist>
PLIST_XML
    launchctl bootout "gui/$UID/$LABEL" >/dev/null 2>&1 || true
    launchctl bootout "gui/$UID/$UPDATE_LABEL" >/dev/null 2>&1 || true
    launchctl bootout "gui/$UID/$AUTOSTART_LABEL" >/dev/null 2>&1 || true
    kill_stray_bots
    cat > "$AUTOSTART_PLIST" <<PLIST_XML
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$AUTOSTART_LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$BOT_HOME/koi-bot.sh</string>
        <string>autostart</string>
    </array>
    <key>StartInterval</key><integer>120</integer>
    <key>RunAtLoad</key><false/>
    <key>StandardOutPath</key><string>$AUTOSTART_LOG</string>
    <key>StandardErrorPath</key><string>$AUTOSTART_LOG</string>
</dict>
</plist>
PLIST_XML
    launchctl bootstrap "gui/$UID" "$PLIST"
    launchctl bootstrap "gui/$UID" "$UPDATE_PLIST"
    launchctl bootstrap "gui/$UID" "$AUTOSTART_PLIST"
    log "launchd agents installed: start at login, restart on crash, hourly update check"
}

cmd_uninstall_launchd() {
    close_status_window
    launchctl bootout "gui/$UID/$LABEL" >/dev/null 2>&1 || true
    launchctl bootout "gui/$UID/$UPDATE_LABEL" >/dev/null 2>&1 || true
    launchctl bootout "gui/$UID/$AUTOSTART_LABEL" >/dev/null 2>&1 || true
    rm -f "$PLIST" "$UPDATE_PLIST" "$AUTOSTART_PLIST"
    log "launchd agents removed"
}

usage() {
    sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

main() {
    local command="${1:-}"
    [ $# -gt 0 ] && shift
    case "$command" in
        install) cmd_install "$@" ;;
        update) cmd_update "$@" ;;
        start) cmd_start "$@" ;;
        stop) cmd_stop "$@" ;;
        restart) cmd_restart "$@" ;;
        autostart) cmd_autostart "$@" ;;
        sprt-mode|sprt) cmd_sprt_mode "$@" ;;
        status) cmd_status "$@" ;;
        reconfigure) write_config; log "reconfigured $CONFIG" ;;
        logs) cmd_logs "$@" ;;
        tournaments) run_koi_cli tournaments "$@" ;;
        join-team) run_koi_cli join-team "$@" ;;
        join-tournament) run_koi_cli join-tournament "$@" ;;
        quota) run_koi_cli quota "$@" ;;
        brain|schedule) run_koi_cli brain "$@" ;;
        set-token) cmd_set_token "$@" ;;
        run) run_foreground ;;
        install-launchd) cmd_install_launchd "$@" ;;
        uninstall-launchd) cmd_uninstall_launchd "$@" ;;
        ''|help|-h|--help) usage ;;
        *) usage; die "unknown command: $command" ;;
    esac
}

main "$@"
