#!/usr/bin/env python3
"""Koi-aware unavoidable-draw offer policy and lichess-bot launcher wrapper.

Standard UCI has no ``offer draw`` command, and lichess-bot's built-in
``draw_or_resign`` filter compares ``abs(score) <= offer_draw_score`` which
breaks under Koi's ``Contempt`` (where search-proven draws score ``-Contempt``,
e.g. ``-50 cp``) and ignores Koi's exact Syzygy ``wdl 0 1000 0`` output.

Running ``lichess-bot`` through this launcher keeps the upstream
``lichess-bot`` git clone completely unmodified while teaching every spawned
game worker to offer (or immediately accept) a draw strictly when Koi
determines that a draw is unavoidable right now — never on speculative
future middlegame repetitions or lines containing captures/pawn pushes:

1. **Syzygy tablebase draw** — ``tbhits > 0``, exact ``wdl 0 1000 0``, and
   ``cp <= 0`` (drawn or blessed-loss; never offers on a cursed win).
2. **Imminent forced rule draw** — ``depth >= 10`` and exact draw score
   (``-Contempt``) where:
   - Koi's move itself (ply 1) or the opponent's *sole* legal reply (ply 2,
     ``legal_moves == 1``) produces stalemate or insufficient material; OR
   - a reversible-only PV prefix (zero captures/pawn pushes) reaches
     threefold repetition within ``<= 4`` plies (with ``halfmove_clock >= 4``)
     or the 50-move rule within ``<= 4`` plies (with ``halfmove_clock >= 96``).
3. **Confirmed multi-move search draw lock** — when ``Contempt > 0`` and a
   transposition-table cutoff truncates the PV, ``>= 4`` consecutive reversible
   depth-12+ moves locked at exact ``-Contempt`` with ``halfmove_clock >= 8``
   and either a late endgame (``<= 8`` pieces) or an actual in-game repetition
   observed during the streak.
4. **Dead-drawn queenless endgame fortress** — ``<= 8`` pieces, no queens,
   ``halfmove_clock >= 30`` (15+ full moves without a capture or pawn push),
   reversible chosen move, ``depth >= 14``, and ``>= 8`` consecutive moves
   within ``+-5 cp`` of zero (or exact ``-Contempt``).
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import logging
import os
import pathlib
import sys
from typing import Any, Callable

logger = logging.getLogger("koi.draw_policy")
resource_logger = logging.getLogger("koi.resource_scaler")


@dataclass(frozen=True)
class KoiDrawConfig:
    """Configuration governing when Koi offers or accepts a draw."""

    enabled: bool = True
    contempt_cp: int = 0
    min_pv_draw_depth: int = 10
    min_pv_draw_ply: int = 10
    max_pv_draw_plies: int = 4
    min_exact_draw_depth: int = 12
    exact_draw_moves: int = 4
    min_exact_draw_halfmove_clock: int = 8
    min_endgame_depth: int = 14
    dead_endgame_moves: int = 8
    dead_endgame_pieces: int = 8
    dead_endgame_score_cp: int = 5
    min_endgame_halfmove_clock: int = 30
    offer_cooldown_moves: int = 5


@dataclass(frozen=True)
class DrawDecision:
    """Outcome of evaluating one Koi move for an unavoidable draw."""

    offer_draw: bool
    reason: str


def extract_relative_cp(score: Any) -> int | None:
    """Return Koi-relative centipawns from a python-chess PovScore, or None."""
    if score is None:
        return None
    relative = getattr(score, "relative", score)
    is_mate = getattr(relative, "is_mate", None)
    if callable(is_mate) and is_mate():
        return None
    score_fn = getattr(relative, "score", None)
    if callable(score_fn):
        value = score_fn()
        return int(value) if value is not None else None
    if isinstance(relative, int):
        return relative
    return None


def is_irreversible_move(board: Any, move: Any) -> bool:
    """True when ``move`` is a capture, pawn move, or loses castling/EP rights."""
    if move is None:
        return False
    for attr in ("is_irreversible", "is_zeroing"):
        fn = getattr(board, attr, None)
        if callable(fn):
            try:
                return bool(fn(move))
            except Exception:
                return True
    return False


def legal_move_count(board: Any) -> int | None:
    """Return the exact number of legal moves in ``board``, or None if unavailable."""
    legal = getattr(board, "legal_moves", None)
    if legal is None:
        return None
    count_fn = getattr(legal, "count", None)
    if callable(count_fn):
        try:
            return int(count_fn())
        except Exception:
            return None
    try:
        return len(list(legal))
    except Exception:
        return None


def has_queens(board: Any) -> bool:
    """True when either side still has a queen on the board."""
    return bool(getattr(board, "queens", 0))


def is_syzygy_draw(info: dict[str, Any], cp: int | None) -> bool:
    """True when Koi emitted an exact Syzygy root draw or blessed-loss WDL."""
    if cp is None or cp > 0:
        return False
    try:
        tbhits = int(info.get("tbhits") or 0)
    except (TypeError, ValueError):
        tbhits = 0
    if tbhits <= 0:
        return False
    wdl = info.get("wdl")
    if wdl is None:
        return False
    rel = getattr(wdl, "relative", wdl)
    wins = getattr(rel, "wins", None)
    draws = getattr(rel, "draws", None)
    losses = getattr(rel, "losses", None)
    return wins == 0 and draws == 1000 and losses == 0


def pv_reaches_imminent_rule_draw(
    board: Any,
    pv: Any,
    *,
    max_plies: int = 4,
) -> str | None:
    """Return the rule-draw reason only when ``pv`` proves an imminent unavoidable draw."""
    if not pv or max_plies <= 0:
        return None
    try:
        sim = board.copy(stack=True)
    except TypeError:
        sim = board.copy()

    root_halfmove = int(board.halfmove_clock)
    saw_irreversible = False
    opp_reply_forced = False

    for ply_in_pv, move in enumerate(pv[:max_plies], start=1):
        try:
            if not sim.is_legal(move):
                break
        except Exception:
            break

        if ply_in_pv == 2:
            opp_reply_forced = legal_move_count(sim) == 1
        if is_irreversible_move(sim, move):
            saw_irreversible = True

        try:
            sim.push(move)
        except Exception:
            break

        if ply_in_pv == 1 or (ply_in_pv == 2 and opp_reply_forced):
            if sim.is_stalemate():
                return "pv_stalemate"
            if sim.is_insufficient_material():
                return "pv_insufficient_material"

        if not saw_irreversible:
            if root_halfmove >= 96 and sim.is_fifty_moves():
                return "pv_fifty_move_rule"
            if root_halfmove >= 4 and sim.is_repetition(3):
                return "pv_threefold_repetition"

    return None


class KoiDrawPolicy:
    """Per-game tracker deciding when Koi considers a draw unavoidable."""

    def __init__(self, config: KoiDrawConfig | None = None) -> None:
        self.config = config or KoiDrawConfig()
        self.exact_draw_streak = 0
        self.streak_saw_repetition = False
        self.dead_endgame_streak = 0
        self.last_offer_ply: int | None = None
        self.offered_syzygy_draw = False

    def reset_streaks(self) -> None:
        self.exact_draw_streak = 0
        self.streak_saw_repetition = False
        self.dead_endgame_streak = 0

    def evaluate(
        self,
        result: Any,
        board: Any,
        *,
        opponent_offered_draw: bool = False,
    ) -> DrawDecision:
        """Inspect one ``PlayResult`` and return whether Koi should offer/accept a draw."""
        cfg = self.config
        move = getattr(result, "move", None)
        if not cfg.enabled or move is None:
            return DrawDecision(False, "disabled")

        info = getattr(result, "info", None) or {}
        cp = extract_relative_cp(info.get("score"))
        if cp is None:
            self.reset_streaks()
            return DrawDecision(False, "no_cp_score")

        try:
            depth = int(info.get("depth") or 0)
        except (TypeError, ValueError):
            depth = 0
        pieces = int(board.occupied).bit_count()
        halfmove = int(board.halfmove_clock)
        game_ply = len(board.move_stack)
        draw_cp = -cfg.contempt_cp
        irreversible = is_irreversible_move(board, move)

        if (
            cfg.contempt_cp > 0
            and cp == draw_cp
            and depth >= cfg.min_exact_draw_depth
            and not irreversible
        ):
            self.exact_draw_streak += 1
            try:
                if board.is_repetition(2):
                    self.streak_saw_repetition = True
            except Exception:
                pass
        else:
            self.exact_draw_streak = 0
            self.streak_saw_repetition = False

        endgame_draw_score = abs(cp) <= cfg.dead_endgame_score_cp or (
            cfg.contempt_cp > 0 and cp == draw_cp
        )
        if (
            pieces <= cfg.dead_endgame_pieces
            and not has_queens(board)
            and halfmove >= cfg.min_endgame_halfmove_clock
            and not irreversible
            and depth >= cfg.min_endgame_depth
            and endgame_draw_score
        ):
            self.dead_endgame_streak += 1
        else:
            self.dead_endgame_streak = 0

        reason: str | None = None
        if is_syzygy_draw(info, cp):
            reason = "syzygy_draw"
        elif depth >= cfg.min_pv_draw_depth and game_ply >= cfg.min_pv_draw_ply and cp == draw_cp:
            pv = info.get("pv") or ()
            if pv and pv[0] == move:
                reason = pv_reaches_imminent_rule_draw(
                    board,
                    pv,
                    max_plies=cfg.max_pv_draw_plies,
                )

        if reason is None and (
            cfg.contempt_cp > 0
            and self.exact_draw_streak >= cfg.exact_draw_moves
            and halfmove >= cfg.min_exact_draw_halfmove_clock
            and (pieces <= cfg.dead_endgame_pieces or self.streak_saw_repetition)
        ):
            reason = "repeated_search_draw"

        if reason is None and self.dead_endgame_streak >= cfg.dead_endgame_moves:
            reason = "dead_endgame_draw"

        if reason is None:
            return DrawDecision(False, "not_unavoidable_draw")

        if opponent_offered_draw:
            self.last_offer_ply = game_ply
            if reason == "syzygy_draw":
                self.offered_syzygy_draw = True
            return DrawDecision(True, reason)

        if reason == "syzygy_draw" and not self.offered_syzygy_draw:
            self.offered_syzygy_draw = True
            self.last_offer_ply = game_ply
            return DrawDecision(True, reason)

        cooldown_plies = max(0, cfg.offer_cooldown_moves) * 2
        if self.last_offer_ply is not None and (game_ply - self.last_offer_ply) < cooldown_plies:
            return DrawDecision(False, f"cooldown:{reason}")

        self.last_offer_ply = game_ply
        if reason == "syzygy_draw":
            self.offered_syzygy_draw = True
        return DrawDecision(True, reason)


def build_policy_config(draw_or_resign: Any, contempt_cp: int) -> KoiDrawConfig:
    """Build a ``KoiDrawConfig`` from lichess-bot's ``draw_or_resign`` block."""
    enabled = bool(getattr(draw_or_resign, "offer_draw_enabled", False))
    try:
        moves = max(1, int(getattr(draw_or_resign, "offer_draw_moves", 8)))
    except (TypeError, ValueError):
        moves = 8
    try:
        pieces = max(2, int(getattr(draw_or_resign, "offer_draw_pieces", 8)))
    except (TypeError, ValueError):
        pieces = 8
    return KoiDrawConfig(
        enabled=enabled,
        contempt_cp=max(0, int(contempt_cp)),
        dead_endgame_moves=moves,
        dead_endgame_pieces=pieces,
    )


@dataclass(frozen=True)
class KoiResourceConfig:
    """Dynamic per-engine Threads/Hash profile based on live concurrent engines."""

    enabled: bool = True
    solo_threads: int = 4
    solo_hash_mb: int = 512
    concurrent_threads: int = 2
    concurrent_hash_mb: int = 256
    quad_threads: int = 1
    quad_hash_mb: int = 128
    min_scale_down_hash_clock_s: float = 5.0
    min_scale_up_hash_clock_s: float = 10.0


def _default_pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class ActiveEngineRegistry:
    """Lightweight PID-marker registry tracking live Koi game engine processes."""

    def __init__(
        self,
        directory: str | pathlib.Path,
        *,
        pid_alive_fn: Callable[[int], bool] | None = None,
    ) -> None:
        self.directory = pathlib.Path(directory)
        self._pid_alive = pid_alive_fn or _default_pid_is_alive

    def register(self, pid: int) -> None:
        if pid <= 0:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        marker = self.directory / str(pid)
        try:
            marker.write_text(f"{pid}\n", encoding="utf-8", newline="\n")
        except OSError:
            pass

    def unregister(self, pid: int) -> None:
        if pid <= 0:
            return
        try:
            (self.directory / str(pid)).unlink(missing_ok=True)
        except OSError:
            pass

    def active_count(self) -> int:
        if not self.directory.is_dir():
            return 1
        live = 0
        try:
            entries = list(self.directory.iterdir())
        except OSError:
            return 1
        for entry in entries:
            try:
                pid = int(entry.name)
            except ValueError:
                continue
            if self._pid_alive(pid):
                live += 1
            else:
                try:
                    entry.unlink(missing_ok=True)
                except OSError:
                    pass
        return max(1, live)


def extract_remaining_clock_s(board: Any, time_limit: Any) -> float | None:
    """Return remaining clock in seconds for the side to move, or None if untimed."""
    if time_limit is None:
        return None
    turn = getattr(board, "turn", None)
    if turn is True:
        val = getattr(time_limit, "white_clock", None)
    elif turn is False:
        val = getattr(time_limit, "black_clock", None)
    else:
        return None
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class KoiResourceScaler:
    """Choose per-engine Threads and Hash across 1, 2, 3-4, and >4 live games."""

    def __init__(self, config: KoiResourceConfig | None = None) -> None:
        self.config = config or KoiResourceConfig()

    def target_for_count(self, active_engines: int) -> tuple[int, int]:
        cfg = self.config
        if active_engines <= 1:
            return (cfg.solo_threads, cfg.solo_hash_mb)
        if active_engines == 2:
            return (cfg.concurrent_threads, cfg.concurrent_hash_mb)
        if active_engines <= 4:
            return (cfg.quad_threads, cfg.quad_hash_mb)
        return (
            max(1, cfg.solo_threads // active_engines),
            max(16, cfg.solo_hash_mb // active_engines),
        )

    def initial_options(self, active_engines: int) -> dict[str, int]:
        if not self.config.enabled:
            return {}
        threads, hash_mb = self.target_for_count(active_engines)
        return {"Threads": threads, "Hash": hash_mb}

    def rebalance_changes(
        self,
        *,
        active_engines: int,
        current_threads: int | None,
        current_hash_mb: int | None,
        remaining_clock_s: float | None = None,
    ) -> dict[str, int]:
        """Return only the UCI options that should change before the next move.

        Returns an empty dict in steady state so python-chess preserves
        ``ponderhit`` with zero ``setoption`` traffic.
        """
        cfg = self.config
        if not cfg.enabled:
            return {}
        target_threads, target_hash_mb = self.target_for_count(active_engines)
        changes: dict[str, int] = {}

        if current_threads != target_threads:
            changes["Threads"] = target_threads

        if current_hash_mb != target_hash_mb:
            scaling_up = current_hash_mb is not None and target_hash_mb > current_hash_mb
            min_clock = (
                cfg.min_scale_up_hash_clock_s if scaling_up else cfg.min_scale_down_hash_clock_s
            )
            if remaining_clock_s is None or remaining_clock_s >= min_clock:
                changes["Hash"] = target_hash_mb

        return changes


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def build_resource_config_from_env() -> KoiResourceConfig:
    """Read dynamic resource-scaling settings from environment variables."""
    return KoiResourceConfig(
        enabled=_env_bool("KOI_BOT_DYNAMIC_RESOURCES", False),
        solo_threads=_env_int("KOI_BOT_SOLO_THREADS", 4, minimum=1),
        solo_hash_mb=_env_int("KOI_BOT_SOLO_HASH", 512, minimum=1),
        concurrent_threads=_env_int("KOI_BOT_CONCURRENT_THREADS", 2, minimum=1),
        concurrent_hash_mb=_env_int("KOI_BOT_CONCURRENT_HASH", 256, minimum=1),
        quad_threads=_env_int("KOI_BOT_QUAD_THREADS", 1, minimum=1),
        quad_hash_mb=_env_int("KOI_BOT_QUAD_HASH", 128, minimum=1),
    )


def _extract_engine_pid(wrapper: Any) -> int:
    get_pid = getattr(wrapper, "get_pid", None)
    if callable(get_pid):
        try:
            raw = get_pid()
            return int(raw)
        except (TypeError, ValueError):
            pass
    return 0


def install_lichess_bot_draw_hook(
    engine_wrapper_module: Any,
    *,
    resource_config: KoiResourceConfig | None = None,
    registry: ActiveEngineRegistry | None = None,
) -> None:
    """Attach Koi's unavoidable-draw policy and dynamic resource scaler to ``EngineWrapper``."""
    wrapper_cls = engine_wrapper_module.EngineWrapper
    if getattr(wrapper_cls, "_koi_draw_hook_installed", False):
        return

    res_cfg = resource_config if resource_config is not None else build_resource_config_from_env()
    reg = registry
    if reg is None:
        reg_dir = os.environ.get("KOI_BOT_ACTIVE_ENGINES_DIR") or os.path.join(
            os.path.expanduser("~"), "koi-bot", ".active-engines"
        )
        reg = ActiveEngineRegistry(reg_dir)
    scaler = KoiResourceScaler(res_cfg)

    orig_configure = wrapper_cls.configure
    orig_search = wrapper_cls.search
    orig_offer_draw_or_resign = wrapper_cls.offer_draw_or_resign
    orig_quit = getattr(wrapper_cls, "quit", None)
    orig_exit = getattr(wrapper_cls, "__exit__", None)

    def _unregister_pid(self: Any) -> None:
        pid = int(getattr(self, "_koi_registered_pid", 0) or 0)
        if pid > 0:
            reg.unregister(pid)
            self._koi_registered_pid = 0

    def _configure(self: Any, options: dict[str, Any], game: Any) -> None:
        effective: dict[str, Any] = dict(options) if isinstance(options, dict) else {}
        if game is not None and res_cfg.enabled:
            pid = _extract_engine_pid(self)
            if pid > 0:
                reg.register(pid)
                self._koi_registered_pid = pid
            active = reg.active_count()
            initial = scaler.initial_options(active)
            for key, val in initial.items():
                if key in effective:
                    effective[key] = val
            self._koi_live_game = True
            self._koi_active_threads = int(effective["Threads"]) if "Threads" in effective else None
            self._koi_active_hash_mb = int(effective["Hash"]) if "Hash" in effective else None
            resource_logger.info(
                "Koi initial resources (active_engines=%d): Threads=%s, Hash=%s MB",
                active,
                self._koi_active_threads,
                self._koi_active_hash_mb,
            )
        else:
            self._koi_live_game = False
            self._koi_active_threads = int(effective["Threads"]) if "Threads" in effective else None
            self._koi_active_hash_mb = int(effective["Hash"]) if "Hash" in effective else None

        merged: dict[str, Any] = dict(effective)
        if game is not None:
            extra_fn = getattr(engine_wrapper_module, "game_specific_options", None)
            if callable(extra_fn):
                extra = extra_fn(game)
                if isinstance(extra, dict):
                    merged.update(extra)
        raw_contempt = merged.get("Contempt", 0)
        try:
            self._koi_contempt_cp = max(0, int(raw_contempt))
        except (TypeError, ValueError):
            self._koi_contempt_cp = 0
        try:
            orig_configure(self, effective, game)
        except Exception:
            _unregister_pid(self)
            raise

    def _rebalance_before_search(self: Any, board: Any, time_limit: Any) -> None:
        if not res_cfg.enabled or not getattr(self, "_koi_live_game", False):
            return
        engine_obj = getattr(self, "engine", None)
        configure_fn = getattr(engine_obj, "configure", None)
        if not callable(configure_fn):
            return
        active = reg.active_count()
        remaining_s = extract_remaining_clock_s(board, time_limit)
        changes = scaler.rebalance_changes(
            active_engines=active,
            current_threads=getattr(self, "_koi_active_threads", None),
            current_hash_mb=getattr(self, "_koi_active_hash_mb", None),
            remaining_clock_s=remaining_s,
        )
        if not changes:
            return
        try:
            configure_fn(changes)
            if "Threads" in changes:
                self._koi_active_threads = changes["Threads"]
            if "Hash" in changes:
                self._koi_active_hash_mb = changes["Hash"]
            resource_logger.info(
                "Koi dynamic rebalance (active_engines=%d): %s",
                active,
                changes,
            )
        except Exception as exc:
            resource_logger.warning("Koi dynamic rebalance skipped (%s): %s", changes, exc)

    def _search(
        self: Any,
        board: Any,
        time_limit: Any,
        ponder: bool,
        draw_offered: bool,
        root_moves: Any,
    ) -> Any:
        _rebalance_before_search(self, board, time_limit)
        self._koi_opponent_draw_offer = bool(draw_offered)
        try:
            return orig_search(self, board, time_limit, ponder, draw_offered, root_moves)
        finally:
            self._koi_opponent_draw_offer = False

    def _offer_draw_or_resign(self: Any, result: Any, board: Any) -> Any:
        prior_draw_offered = bool(getattr(result, "draw_offered", False))
        result = orig_offer_draw_or_resign(self, result, board)
        # Preserve stock resignation logic, but replace stock score-range draw
        # offers (which ignore Contempt) with Koi's unavoidable-draw policy.
        result.draw_offered = prior_draw_offered
        if not result.draw_offered:
            policy = getattr(self, "_koi_draw_policy", None)
            contempt_cp = int(getattr(self, "_koi_contempt_cp", 0))
            if policy is None or policy.config.contempt_cp != contempt_cp:
                policy = KoiDrawPolicy(build_policy_config(self.draw_or_resign, contempt_cp))
                self._koi_draw_policy = policy
            opponent_offered = bool(getattr(self, "_koi_opponent_draw_offer", False))
            decision = policy.evaluate(result, board, opponent_offered_draw=opponent_offered)
            if decision.offer_draw:
                result.draw_offered = True
                action = "Accepting opponent draw offer" if opponent_offered else "Offering draw"
                logger.info(
                    "%s (%s; contempt=%d, pieces=%d, halfmove=%d)",
                    action,
                    decision.reason,
                    policy.config.contempt_cp,
                    int(board.occupied).bit_count(),
                    int(board.halfmove_clock),
                )
        return result

    wrapper_cls.configure = _configure
    wrapper_cls.search = _search
    wrapper_cls.offer_draw_or_resign = _offer_draw_or_resign
    if callable(orig_quit):
        def _quit(self: Any) -> Any:
            try:
                return orig_quit(self)
            finally:
                _unregister_pid(self)
        wrapper_cls.quit = _quit
    if callable(orig_exit):
        def _exit(self: Any, exc_type: Any, exc_value: Any, traceback: Any) -> Any:
            try:
                return orig_exit(self, exc_type, exc_value, traceback)
            finally:
                _unregister_pid(self)
        wrapper_cls.__exit__ = _exit
    wrapper_cls._koi_draw_hook_installed = True


def install_lichess_bot_matchmaking_hook(
    matchmaking_module: Any,
    *,
    during_game_wait_s: int | None = None,
    later_cooldown_s: int | None = None,
) -> None:
    """Allow smooth concurrent outgoing challenges during active games.

    1. Replaces upstream lichess-bot's hardcoded 10-minute ``max_wait_time``
       with ``KOI_BOT_DURING_GAME_WAIT_S`` (default 60 s, matching
       ``min_wait_time``) when ``allow_during_games`` is enabled.
    2. Caps outgoing challenges when ``len(active_games) + len(challenge_queue)``
       reaches ``config.challenge.concurrency`` (even with human games active).
    3. Excludes currently-active opponents during ``choose_opponent()`` so Koi
       seeks distinct concurrent opponents instead of triggering busy declines.
    4. Shortens temporary ``later`` ("not right now") busy-decline cooldowns
       from 24 hours to ``KOI_BOT_LATER_COOLDOWN_S`` (default 600 s = 10 min)
       so long concurrent runs do not exhaust the online bot pool.
    """
    cls = matchmaking_module.Matchmaking
    if getattr(cls, "_koi_matchmaking_hook_installed", False):
        return

    wait_s = (
        max(60, int(during_game_wait_s))
        if during_game_wait_s is not None
        else _env_int("KOI_BOT_DURING_GAME_WAIT_S", 60, minimum=60)
    )
    busy_s = (
        max(60, int(later_cooldown_s))
        if later_cooldown_s is not None
        else _env_int("KOI_BOT_LATER_COOLDOWN_S", 600, minimum=60)
    )
    orig_init = cls.__init__
    orig_challenge = cls.challenge
    orig_in_block_list = getattr(cls, "in_block_list", None)
    orig_declined_challenge = getattr(cls, "declined_challenge", None)

    def _init(self: Any, li: Any, config: Any, user_profile: Any) -> None:
        orig_init(self, li, config, user_profile)
        self._koi_active_opponents: set[str] = set()
        challenge_cfg = getattr(config, "challenge", None)
        raw_concurrency = getattr(challenge_cfg, "concurrency", None)
        try:
            self._koi_max_games = max(1, int(raw_concurrency)) if raw_concurrency is not None else None
        except (TypeError, ValueError):
            self._koi_max_games = None
        if getattr(self.matchmaking_cfg, "allow_during_games", False):
            self.max_wait_time = datetime.timedelta(seconds=wait_s)
            logger.info(
                "Koi matchmaking active during games: max_wait_time=%ds, max_games=%s, later_cooldown=%ds",
                wait_s,
                self._koi_max_games,
                busy_s,
            )

    def _challenge(
        self: Any,
        active_games: dict[str, str],
        challenge_queue: Any,
        max_bot_games: int,
    ) -> Any:
        total_cap = getattr(self, "_koi_max_games", None)
        if total_cap is not None and (len(active_games) + len(challenge_queue)) >= total_cap:
            return None
        self._koi_active_opponents = {
            name.split()[-1].lower()
            for name in active_games.values()
            if isinstance(name, str) and name.strip()
        }
        try:
            return orig_challenge(self, active_games, challenge_queue, max_bot_games)
        finally:
            self._koi_active_opponents = set()

    cls.__init__ = _init
    cls.challenge = _challenge
    if callable(orig_in_block_list):
        def _in_block_list(self: Any, username: str) -> bool:
            if isinstance(username, str) and username.split()[-1].lower() in getattr(
                self, "_koi_active_opponents", ()
            ):
                return True
            return bool(orig_in_block_list(self, username))
        cls.in_block_list = _in_block_list
    if callable(orig_declined_challenge):
        def _declined_challenge(self: Any, event: Any, active_games: dict[str, str]) -> Any:
            result = orig_declined_challenge(self, event, active_games)
            try:
                challenge_data = event.get("challenge", {}) if isinstance(event, dict) else {}
                reason_key = str(challenge_data.get("declineReasonKey", "")).lower()
                if reason_key == "later" and not getattr(self, "permablock", False):
                    dest = challenge_data.get("destUser") or {}
                    opponent_name = str(dest.get("name") or dest.get("id") or "")
                    table = getattr(self, "challenge_type_acceptable", None)
                    add_filter = getattr(self, "add_challenge_filter", None)
                    if (
                        opponent_name
                        and isinstance(table, dict)
                        and (opponent_name, "") in table
                        and callable(add_filter)
                    ):
                        add_filter(
                            opponent_name,
                            "",
                            datetime.timedelta(seconds=busy_s),
                            add_to_file=False,
                        )
            except Exception:
                pass
            return result
        cls.declined_challenge = _declined_challenge
    cls._koi_matchmaking_hook_installed = True


def _activate_hook_for_lichess_bot() -> None:
    lichess_dir = os.environ.get("KOI_BOT_LICHESS_DIR") or os.getcwd()
    if lichess_dir and lichess_dir not in sys.path:
        sys.path.insert(0, lichess_dir)
    from lib import engine_wrapper, matchmaking

    install_lichess_bot_draw_hook(engine_wrapper)
    install_lichess_bot_matchmaking_hook(matchmaking)


# Executed in both the parent process and every multiprocessing "spawn" worker
# when launched by koi-bot.sh.  Importing this module in tests leaves it inert.
if os.environ.get("KOI_BOT_ENABLE_DRAW_HOOK") == "1":
    _activate_hook_for_lichess_bot()


def main() -> None:
    os.environ["KOI_BOT_ENABLE_DRAW_HOOK"] = "1"
    _activate_hook_for_lichess_bot()
    from lib.lichess_bot import start_program

    start_program()


if __name__ == "__main__":
    main()
