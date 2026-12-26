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
import json
import logging
import os
import pathlib
import re
import ssl
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger("koi.draw_policy")
resource_logger = logging.getLogger("koi.resource_scaler")
tournament_logger = logging.getLogger("koi.tournaments")
quota_logger = logging.getLogger("koi.quota_pacer")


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
    human_light_mode: bool = True
    human_threads: int = 1
    human_hash_mb: int = 64
    human_ponder: bool = False
    human_nice: int = 10


def is_human_game(game: Any) -> bool:
    """True when ``game`` is a live game whose opponent is explicitly a human."""
    if game is None:
        return False
    opponent = getattr(game, "opponent", None)
    return getattr(opponent, "is_bot", None) is False


def _default_set_process_nice(pid: int, nice_value: int) -> bool:
    if pid <= 0 or nice_value <= 0:
        return False
    setprio = getattr(os, "setpriority", None)
    prio_proc = getattr(os, "PRIO_PROCESS", None)
    if not callable(setprio) or prio_proc is None:
        return False
    try:
        setprio(prio_proc, pid, int(nice_value))
        return True
    except OSError:
        return False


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

    def human_options(self) -> dict[str, int]:
        """Return lightweight UCI resource options for games against human players."""
        if not self.config.human_light_mode:
            return {}
        return {"Threads": self.config.human_threads, "Hash": self.config.human_hash_mb}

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
    """Read dynamic resource-scaling and human-game light-hardware settings from env."""
    return KoiResourceConfig(
        enabled=_env_bool("KOI_BOT_DYNAMIC_RESOURCES", False),
        solo_threads=_env_int("KOI_BOT_SOLO_THREADS", 4, minimum=1),
        solo_hash_mb=_env_int("KOI_BOT_SOLO_HASH", 512, minimum=1),
        concurrent_threads=_env_int("KOI_BOT_CONCURRENT_THREADS", 2, minimum=1),
        concurrent_hash_mb=_env_int("KOI_BOT_CONCURRENT_HASH", 256, minimum=1),
        quad_threads=_env_int("KOI_BOT_QUAD_THREADS", 1, minimum=1),
        quad_hash_mb=_env_int("KOI_BOT_QUAD_HASH", 128, minimum=1),
        human_light_mode=_env_bool("KOI_BOT_HUMAN_LIGHT_MODE", True),
        human_threads=_env_int("KOI_BOT_HUMAN_THREADS", 1, minimum=1),
        human_hash_mb=_env_int("KOI_BOT_HUMAN_HASH", 64, minimum=16),
        human_ponder=_env_bool("KOI_BOT_HUMAN_PONDER", False),
        human_nice=_env_int("KOI_BOT_HUMAN_NICE", 10, minimum=0),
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
    set_nice_fn: Callable[[int, int], bool] | None = None,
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
    apply_nice = set_nice_fn or _default_set_process_nice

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
        human_game = is_human_game(game)
        self._koi_is_human_game = human_game
        if human_game and res_cfg.human_light_mode:
            # Keep human games on a lightweight hardware budget (never scaling up
            # to solo-bot 4T/512MB, never pondering on the human's clock, and
            # never causing concurrent bot games to shrink/wipe their TT).
            pid = _extract_engine_pid(self)
            for key, val in scaler.human_options().items():
                if key in effective:
                    effective[key] = val
            niced = False
            if pid > 0 and res_cfg.human_nice > 0:
                niced = bool(apply_nice(pid, res_cfg.human_nice))
            self._koi_live_game = True
            self._koi_active_threads = int(effective["Threads"]) if "Threads" in effective else None
            self._koi_active_hash_mb = int(effective["Hash"]) if "Hash" in effective else None
            opp_name = str(getattr(getattr(game, "opponent", None), "name", "") or "human")
            resource_logger.info(
                "Koi human-game light profile (opponent=%s, pid=%s): Threads=%s, Hash=%s MB, ponder=%s, nice=%s",
                opp_name,
                pid or "n/a",
                self._koi_active_threads,
                self._koi_active_hash_mb,
                res_cfg.human_ponder,
                res_cfg.human_nice if niced else "default",
            )
        elif game is not None and res_cfg.enabled:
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
        if getattr(self, "_koi_is_human_game", False) and res_cfg.human_light_mode:
            return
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
        effective_ponder = (
            bool(ponder) and res_cfg.human_ponder
            if (getattr(self, "_koi_is_human_game", False) and res_cfg.human_light_mode)
            else ponder
        )
        self._koi_opponent_draw_offer = bool(draw_offered)
        try:
            return orig_search(self, board, time_limit, effective_ponder, draw_offered, root_moves)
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


DEFAULT_BOT_TOURNAMENT_TEAMS: tuple[str, ...] = (
    "daily-bot-tournaments",
    "lichess-bots",
    "bots-fan-club",
    "darkonbot",
)

ALLOWED_TOURNAMENT_VARIANTS: frozenset[str] = frozenset({"standard"})
ALLOWED_TOURNAMENT_PERFS: frozenset[str] = frozenset({"bullet", "blitz", "rapid", "classical"})


@dataclass(frozen=True)
class KoiTournamentConfig:
    """Configuration for automated Lichess bot-tournament discovery and joining."""

    enabled: bool = True
    teams: tuple[str, ...] = DEFAULT_BOT_TOURNAMENT_TEAMS
    auto_join_teams: bool = True
    include_swiss: bool = True
    allowed_variants: frozenset[str] = ALLOWED_TOURNAMENT_VARIANTS
    allowed_perfs: frozenset[str] = ALLOWED_TOURNAMENT_PERFS
    join_horizon_s: int = 172_800
    poll_interval_s: int = 300
    pair_keepalive_s: int = 45
    max_per_team: int = 20


def _parse_team_list(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_BOT_TOURNAMENT_TEAMS
    seen: set[str] = set()
    teams: list[str] = []
    for part in raw.split(","):
        slug = part.strip().lower()
        if slug and slug not in seen:
            seen.add(slug)
            teams.append(slug)
    return tuple(teams)


def build_tournament_config_from_env() -> KoiTournamentConfig:
    """Read bot tournament settings from environment variables."""
    pair_s = min(55, max(15, _env_int("KOI_BOT_TOURNAMENT_PAIR_S", 45, minimum=15)))
    return KoiTournamentConfig(
        enabled=_env_bool("KOI_BOT_TOURNAMENTS", True),
        teams=_parse_team_list(os.environ.get("KOI_BOT_TOURNAMENT_TEAMS")),
        auto_join_teams=_env_bool("KOI_BOT_AUTO_JOIN_TEAMS", True),
        include_swiss=_env_bool("KOI_BOT_TOURNAMENT_SWISS", True),
        join_horizon_s=_env_int("KOI_BOT_TOURNAMENT_JOIN_HORIZON_S", 172_800, minimum=60),
        poll_interval_s=_env_int("KOI_BOT_TOURNAMENT_POLL_S", 300, minimum=30),
        pair_keepalive_s=pair_s,
    )


def parse_tournament_identifier(raw: str, *, default_kind: str = "arena") -> tuple[str, str]:
    """Parse a tournament ID or Lichess tournament/swiss URL into ``(kind, id)``."""
    text = raw.strip()
    if not text:
        raise ValueError("empty tournament identifier")
    match = re.search(r"/(tournament|swiss)/([A-Za-z0-9_-]+)", text)
    if match:
        kind = "swiss" if match.group(1) == "swiss" else "arena"
        return (kind, match.group(2))
    cleaned = text.strip("/").split("?")[0].split("#")[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,32}", cleaned):
        raise ValueError(f"invalid tournament identifier: {raw!r}")
    kind = "swiss" if default_kind == "swiss" else "arena"
    return (kind, cleaned)


def extract_variant_key(item: dict[str, Any]) -> str:
    """Extract normalized Lichess variant key from summary or detail JSON."""
    variant = item.get("variant")
    if isinstance(variant, dict):
        return str(variant.get("key") or variant.get("name") or "").strip().lower()
    if isinstance(variant, str):
        return variant.strip().lower()
    return ""


def classify_clock_perf(clock: Any, perf: Any = None) -> str | None:
    """Return canonical Lichess speed/perf key, rejecting ultraBullet and untimed events."""
    if isinstance(perf, dict):
        key = str(perf.get("key") or "").strip()
        if key:
            return key
    elif isinstance(perf, str) and perf.strip():
        return perf.strip()

    if not isinstance(clock, dict):
        return None
    try:
        limit = float(clock.get("limit", 0))
        inc = float(clock.get("increment", 0))
    except (TypeError, ValueError):
        return None
    if limit <= 0 and inc <= 0:
        return None
    # Lichess treats sub-minute zero-increment games (e.g. 15+0, 30+0) as
    # ultraBullet, which is outside Koi's allowed real-time pools.
    if limit < 60 and inc == 0:
        return "ultraBullet"
    estimated = limit + 40.0 * inc
    if estimated < 29:
        return "ultraBullet"
    if estimated < 179:
        return "bullet"
    if estimated < 479:
        return "blitz"
    if estimated < 1499:
        return "rapid"
    return "classical"


def parse_timestamp_s(value: Any) -> float | None:
    """Parse Lichess epoch-ms integer or ISO-8601 UTC timestamp to Unix seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        ts = float(value)
        return ts / 1000.0 if ts > 1e11 else ts
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _normalize_tournament_status(raw: Any) -> str:
    if isinstance(raw, int):
        return {10: "created", 20: "started", 30: "finished"}.get(raw, "unknown")
    if isinstance(raw, str):
        return raw.strip().lower()
    return "unknown"


_SSL_CONTEXT: ssl.SSLContext | None = None


def _get_ssl_context() -> ssl.SSLContext:
    global _SSL_CONTEXT
    if _SSL_CONTEXT is None:
        cafile: str | None = None
        try:
            import certifi  # type: ignore[import-not-found]

            cafile = certifi.where()
        except Exception:
            cafile = None
        _SSL_CONTEXT = (
            ssl.create_default_context(cafile=cafile)
            if cafile
            else ssl.create_default_context()
        )
    return _SSL_CONTEXT


def _default_http_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: float = 15.0,
) -> tuple[int, str, dict[str, str]]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_get_ssl_context()) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return (resp.status, resp.read().decode("utf-8", errors="replace"), resp_headers)
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        finally:
            try:
                exc.close()
            except Exception:
                pass
        return (exc.code, body, resp_headers)
    except Exception as exc:
        return (0, str(exc), {})


def _parse_ndjson(body: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in body.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            items.append(parsed)
    return items


class KoiTournamentManager:
    """Discovers and joins eligible Lichess bot Arenas and Swiss tournaments.

    Follows Lichess's official Arena/Swiss/Team OpenAPI contracts:
    - Verifies ``tournament:write`` and ``team:write`` OAuth scopes via
      ``POST /api/token/test`` (without ever logging the token).
    - Auto-joins configured open bot teams (``POST /team/{id}/join``) and scans
      all teams the bot belongs to (``GET /api/team/of/{username}``).
    - Strictly filters to standard chess in allowed real-time pools
      (``bullet``, ``blitz``, ``rapid``, ``classical``), non-password-protected,
      with ``botsAllowed == True`` and ``verdicts.accepted == True``.
    - Joins upcoming (``created``) Arenas and Swiss tournaments once, and pins
      at most ONE ``started`` Arena at a time, refreshing ``pairMeAsap=true``
      every ``pair_keepalive_s`` (< 60 s) so API bots stay paired without
      thrashing between overlapping Arenas.
    """

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        username: str,
        config: KoiTournamentConfig | None = None,
        request_fn: Callable[..., tuple[int, str, dict[str, str]]] | None = None,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token.strip()
        self.username = username.strip()
        self.config = config or KoiTournamentConfig()
        self._request = request_fn or _default_http_request
        self._now = now_fn or time.time

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.token_scopes: frozenset[str] | None = None
        self._last_scope_check_at = 0.0
        self._last_missing_scope_warn_at = 0.0
        self._last_poll_at = 0.0
        self._last_pair_ping_at = 0.0
        self._last_active_status_check_at = 0.0
        self._rate_limit_until = 0.0

        self.joined_teams: set[str] = set()
        self._team_join_retry_after: dict[str, float] = {}
        self.joined_arenas: set[str] = set()
        self.joined_swiss: set[str] = set()
        self.skipped_tournaments: set[str] = set()

        self.active_arena_id: str | None = None
        self.active_arena_team: str | None = None
        self.active_arena_name: str = ""

    @property
    def has_tournament_write(self) -> bool:
        return self.token_scopes is None or "tournament:write" in self.token_scopes

    @property
    def has_team_write(self) -> bool:
        return self.token_scopes is None or "team:write" in self.token_scopes

    @property
    def has_active_tournament(self) -> bool:
        with self._lock:
            return self.active_arena_id is not None

    def _headers(self, *, auth: bool = True, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": "application/json, application/x-ndjson",
            "User-Agent": "koi-lichess-bot-tournaments",
        }
        if auth and self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _handle_rate_limit(self, status: int, resp_headers: dict[str, str]) -> bool:
        if status != 429:
            return False
        retry_after = 60.0
        raw = resp_headers.get("retry-after")
        if raw:
            try:
                retry_after = max(15.0, min(600.0, float(raw)))
            except ValueError:
                pass
        self._rate_limit_until = max(self._rate_limit_until, self._now() + retry_after)
        tournament_logger.warning(
            "Koi tournaments rate-limited (HTTP 429); backing off %.0fs", retry_after
        )
        return True

    def check_token_scopes(self, *, force: bool = False) -> frozenset[str] | None:
        now = self._now()
        if not force and self.token_scopes is not None and (now - self._last_scope_check_at) < 21_600:
            return self.token_scopes
        status, body, resp_headers = self._request(
            "POST",
            f"{self.base_url}/api/token/test",
            headers={"Accept": "application/json", "Content-Type": "text/plain"},
            data=self._token.encode("utf-8"),
            timeout=15.0,
        )
        self._last_scope_check_at = now
        if self._handle_rate_limit(status, resp_headers):
            return self.token_scopes
        if status != 200:
            return self.token_scopes
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return self.token_scopes
        info = payload.get(self._token) if isinstance(payload, dict) else None
        if isinstance(info, dict):
            raw_scopes = str(info.get("scopes") or "")
            self.token_scopes = frozenset(s.strip() for s in raw_scopes.split(",") if s.strip())
            if "tournament:write" not in self.token_scopes and (
                now - self._last_missing_scope_warn_at >= 21_600 or self._last_missing_scope_warn_at == 0.0
            ):
                self._last_missing_scope_warn_at = now
                tournament_logger.warning(
                    "Koi tournament auto-join paused: Lichess token lacks 'tournament:write' scope "
                    "(current scopes: %s). Generate a token with 'bot:play', 'team:write', and "
                    "'tournament:write', then run 'koi-bot.sh set-token <token> && koi-bot.sh restart'. "
                    "(Tournaments joined manually in a browser will still be played automatically.)",
                    ",".join(sorted(self.token_scopes)) or "none",
                )
        return self.token_scopes

    def fetch_joined_teams(self) -> set[str]:
        if not self.username:
            return set(self.joined_teams)
        status, body, resp_headers = self._request(
            "GET",
            f"{self.base_url}/api/team/of/{urllib.parse.quote(self.username)}",
            headers=self._headers(auth=True),
            timeout=15.0,
        )
        if self._handle_rate_limit(status, resp_headers) or status != 200:
            return set(self.joined_teams)
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return set(self.joined_teams)
        if isinstance(payload, list):
            teams = {
                str(entry.get("id") or "").strip().lower()
                for entry in payload
                if isinstance(entry, dict) and entry.get("id")
            }
            self.joined_teams = teams
        return set(self.joined_teams)

    def join_team(
        self,
        team_id: str,
        *,
        password: str | None = None,
        message: str | None = None,
    ) -> tuple[bool, str]:
        slug = team_id.strip().lower()
        if not slug:
            return (False, "empty team id")
        fields: dict[str, str] = {}
        if password:
            fields["password"] = password
        if message:
            fields["message"] = message
        encoded = urllib.parse.urlencode(fields).encode("utf-8") if fields else b""
        status, body, resp_headers = self._request(
            "POST",
            f"{self.base_url}/team/{urllib.parse.quote(slug)}/join",
            headers=self._headers(
                auth=True,
                content_type="application/x-www-form-urlencoded",
            ),
            data=encoded,
            timeout=15.0,
        )
        self._handle_rate_limit(status, resp_headers)
        if status == 200:
            self.joined_teams.add(slug)
            return (True, "joined")
        return (False, f"HTTP {status}: {body.strip()[:160]}")

    def sync_teams(self) -> set[str]:
        teams = self.fetch_joined_teams()
        if not self.config.auto_join_teams or not self.has_team_write:
            return teams
        now = self._now()
        for team_id in self.config.teams:
            if team_id in teams:
                continue
            if now < self._team_join_retry_after.get(team_id, 0.0):
                continue
            if now < self._rate_limit_until:
                break
            status, body, resp_headers = self._request(
                "GET",
                f"{self.base_url}/api/team/{urllib.parse.quote(team_id)}",
                headers=self._headers(auth=True),
                timeout=15.0,
            )
            if self._handle_rate_limit(status, resp_headers):
                break
            if status != 200:
                self._team_join_retry_after[team_id] = now + 21_600
                continue
            try:
                info = json.loads(body)
            except json.JSONDecodeError:
                self._team_join_retry_after[team_id] = now + 21_600
                continue
            if not isinstance(info, dict) or not info.get("open", False):
                self._team_join_retry_after[team_id] = now + 21_600
                tournament_logger.info(
                    "Koi skipping closed/approval-only bot team '%s'", team_id
                )
                continue
            ok, msg = self.join_team(team_id)
            if ok:
                teams.add(team_id)
                tournament_logger.info("Koi joined open bot team '%s'", team_id)
            else:
                self._team_join_retry_after[team_id] = now + 21_600
                tournament_logger.warning("Koi failed to join bot team '%s': %s", team_id, msg)
        return teams

    def is_summary_candidate(
        self,
        item: dict[str, Any],
        *,
        kind: str,
        now_ts: float | None = None,
    ) -> bool:
        tid = str(item.get("id") or "").strip()
        if not tid or tid in self.skipped_tournaments:
            return False
        status = _normalize_tournament_status(item.get("status"))
        if status not in ("created", "started"):
            return False
        if item.get("hasPassword") or item.get("private"):
            return False
        variant = extract_variant_key(item)
        if variant not in self.config.allowed_variants:
            return False
        perf = classify_clock_perf(item.get("clock"), item.get("perf"))
        if perf not in self.config.allowed_perfs:
            return False
        if status == "created":
            starts_at = parse_timestamp_s(item.get("startsAt"))
            now = self._now() if now_ts is None else now_ts
            if starts_at is not None and starts_at > (now + self.config.join_horizon_s):
                return False
        if kind == "arena" and item.get("botsAllowed") is False:
            return False
        return True

    def evaluate_arena_detail(
        self,
        detail: dict[str, Any],
        joined_teams: set[str],
        *,
        now_ts: float | None = None,
    ) -> tuple[bool, str | None, str]:
        if detail.get("isFinished"):
            return (False, None, "finished")
        if detail.get("hasPassword") or detail.get("private"):
            return (False, None, "password_or_private")
        if detail.get("botsAllowed") is not True:
            return (False, None, "bots_not_allowed")
        variant = extract_variant_key(detail)
        if variant not in self.config.allowed_variants:
            return (False, None, f"unsupported_variant:{variant}")
        perf = classify_clock_perf(detail.get("clock"), detail.get("perf"))
        if perf not in self.config.allowed_perfs:
            return (False, None, f"unsupported_perf:{perf}")
        if not detail.get("isStarted"):
            starts_at = parse_timestamp_s(detail.get("startsAt"))
            now = self._now() if now_ts is None else now_ts
            if starts_at is not None and starts_at > (now + self.config.join_horizon_s):
                return (False, None, "outside_join_horizon")
        verdicts = detail.get("verdicts")
        if isinstance(verdicts, dict) and verdicts.get("accepted") is not True:
            return (False, None, "verdicts_rejected")

        team_id: str | None = None
        team_battle = detail.get("teamBattle")
        if isinstance(team_battle, dict):
            battle_teams = team_battle.get("teams")
            if isinstance(battle_teams, dict):
                battle_map = {str(k).lower(): str(k) for k in battle_teams}
                # Prefer configured teams in priority order, then any joined team.
                for preferred in self.config.teams:
                    if preferred in joined_teams and preferred in battle_map:
                        team_id = battle_map[preferred]
                        break
                if team_id is None:
                    for member_team in sorted(joined_teams):
                        if member_team in battle_map:
                            team_id = battle_map[member_team]
                            break
                if team_id is None:
                    return (False, None, "not_in_team_battle")
        return (True, team_id, "eligible")

    def evaluate_swiss_detail(
        self,
        detail: dict[str, Any],
        *,
        now_ts: float | None = None,
    ) -> tuple[bool, str]:
        status = _normalize_tournament_status(detail.get("status"))
        if status not in ("created", "started"):
            return (False, f"status:{status}")
        if detail.get("hasPassword") or detail.get("private"):
            return (False, "password_or_private")
        variant = extract_variant_key(detail)
        if variant not in self.config.allowed_variants:
            return (False, f"unsupported_variant:{variant}")
        perf = classify_clock_perf(detail.get("clock"), detail.get("perf"))
        if perf not in self.config.allowed_perfs:
            return (False, f"unsupported_perf:{perf}")
        if status == "created":
            starts_at = parse_timestamp_s(detail.get("startsAt"))
            now = self._now() if now_ts is None else now_ts
            if starts_at is not None and starts_at > (now + self.config.join_horizon_s):
                return (False, "outside_join_horizon")
        verdicts = detail.get("verdicts")
        if not isinstance(verdicts, dict) or verdicts.get("accepted") is not True:
            return (False, "verdicts_rejected")
        return (True, "eligible")

    def fetch_arena_detail(self, tournament_id: str) -> dict[str, Any] | None:
        status, body, resp_headers = self._request(
            "GET",
            f"{self.base_url}/api/tournament/{urllib.parse.quote(tournament_id)}",
            headers=self._headers(auth=True),
            timeout=15.0,
        )
        if self._handle_rate_limit(status, resp_headers) or status != 200:
            return None
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def fetch_swiss_detail(self, swiss_id: str) -> dict[str, Any] | None:
        status, body, resp_headers = self._request(
            "GET",
            f"{self.base_url}/api/swiss/{urllib.parse.quote(swiss_id)}",
            headers=self._headers(auth=True),
            timeout=15.0,
        )
        if self._handle_rate_limit(status, resp_headers) or status != 200:
            return None
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def join_arena(
        self,
        tournament_id: str,
        *,
        team: str | None = None,
        password: str | None = None,
        pair_me_asap: bool = False,
    ) -> tuple[bool, int, str]:
        fields: dict[str, str] = {}
        if team:
            fields["team"] = team
        if password:
            fields["password"] = password
        if pair_me_asap:
            fields["pairMeAsap"] = "true"
        encoded = urllib.parse.urlencode(fields).encode("utf-8") if fields else b""
        status, body, resp_headers = self._request(
            "POST",
            f"{self.base_url}/api/tournament/{urllib.parse.quote(tournament_id)}/join",
            headers=self._headers(
                auth=True,
                content_type="application/x-www-form-urlencoded",
            ),
            data=encoded,
            timeout=15.0,
        )
        self._handle_rate_limit(status, resp_headers)
        if status == 200:
            self.joined_arenas.add(tournament_id)
            return (True, status, "ok")
        return (False, status, body.strip()[:200])

    def join_swiss(
        self,
        swiss_id: str,
        *,
        password: str | None = None,
    ) -> tuple[bool, int, str]:
        fields: dict[str, str] = {}
        if password:
            fields["password"] = password
        encoded = urllib.parse.urlencode(fields).encode("utf-8") if fields else b""
        status, body, resp_headers = self._request(
            "POST",
            f"{self.base_url}/api/swiss/{urllib.parse.quote(swiss_id)}/join",
            headers=self._headers(
                auth=True,
                content_type="application/x-www-form-urlencoded",
            ),
            data=encoded,
            timeout=15.0,
        )
        self._handle_rate_limit(status, resp_headers)
        if status == 200:
            self.joined_swiss.add(swiss_id)
            return (True, status, "ok")
        return (False, status, body.strip()[:200])

    def _fetch_team_tournaments(self, team_id: str, kind: str, status_filter: str) -> list[dict[str, Any]]:
        url = (
            f"{self.base_url}/api/team/{urllib.parse.quote(team_id)}/{kind}"
            f"?max={self.config.max_per_team}&status={status_filter}"
        )
        status, body, resp_headers = self._request(
            "GET",
            url,
            headers=self._headers(auth=True),
            timeout=15.0,
        )
        if self._handle_rate_limit(status, resp_headers) or status != 200:
            return []
        return _parse_ndjson(body)

    def discover_candidates(
        self,
        teams: set[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return deduplicated ``(eligible_arenas, eligible_swiss)`` detail dicts."""
        seen_arena_ids: set[str] = set()
        seen_swiss_ids: set[str] = set()
        arenas: list[dict[str, Any]] = []
        swiss_list: list[dict[str, Any]] = []
        now = self._now()

        for team_id in sorted(teams):
            if self._now() < self._rate_limit_until:
                break
            for status_filter in ("started", "created"):
                for summary in self._fetch_team_tournaments(team_id, "arena", status_filter):
                    tid = str(summary.get("id") or "").strip()
                    if not tid or tid in seen_arena_ids:
                        continue
                    seen_arena_ids.add(tid)
                    if not self.is_summary_candidate(summary, kind="arena", now_ts=now):
                        continue
                    detail = self.fetch_arena_detail(tid)
                    if detail is None:
                        continue
                    eligible, chosen_team, reason = self.evaluate_arena_detail(
                        detail, teams, now_ts=now
                    )
                    if eligible:
                        detail["_koi_team"] = chosen_team
                        arenas.append(detail)
                    elif reason in ("finished", "bots_not_allowed", "password_or_private"):
                        self.skipped_tournaments.add(tid)

            if self.config.include_swiss and self._now() >= self._rate_limit_until:
                for status_filter in ("started", "created"):
                    for summary in self._fetch_team_tournaments(team_id, "swiss", status_filter):
                        sid = str(summary.get("id") or "").strip()
                        if not sid or sid in seen_swiss_ids:
                            continue
                        seen_swiss_ids.add(sid)
                        if not self.is_summary_candidate(summary, kind="swiss", now_ts=now):
                            continue
                        detail = self.fetch_swiss_detail(sid)
                        if detail is None:
                            continue
                        eligible, reason = self.evaluate_swiss_detail(detail, now_ts=now)
                        if eligible:
                            swiss_list.append(detail)
                        elif reason in ("password_or_private", "verdicts_rejected"):
                            self.skipped_tournaments.add(sid)
        return (arenas, swiss_list)

    def _clear_active_arena(self, reason: str) -> None:
        with self._lock:
            old_id = self.active_arena_id
            old_name = self.active_arena_name
            self.active_arena_id = None
            self.active_arena_team = None
            self.active_arena_name = ""
        if old_id:
            self.skipped_tournaments.add(old_id)
            tournament_logger.info(
                "Koi finished active bot arena %s (%s): %s", old_id, old_name, reason
            )

    def _refresh_active_arena(self) -> None:
        with self._lock:
            arena_id = self.active_arena_id
            arena_team = self.active_arena_team
        if not arena_id:
            return
        now = self._now()
        if now < self._rate_limit_until:
            return
        if (now - self._last_active_status_check_at) >= 120:
            self._last_active_status_check_at = now
            detail = self.fetch_arena_detail(arena_id)
            if detail is not None and detail.get("isFinished"):
                self._clear_active_arena("arena_finished")
                return
        if (now - self._last_pair_ping_at) >= self.config.pair_keepalive_s:
            self._last_pair_ping_at = now
            ok, status, msg = self.join_arena(
                arena_id, team=arena_team, pair_me_asap=True
            )
            if not ok:
                if status in (401, 403):
                    self.check_token_scopes(force=True)
                    with self._lock:
                        self.active_arena_id = None
                        self.active_arena_team = None
                        self.active_arena_name = ""
                elif status == 400:
                    self._clear_active_arena(f"rejected ({msg})")
                else:
                    tournament_logger.warning(
                        "Koi pairMeAsap refresh failed for arena %s: HTTP %d %s",
                        arena_id,
                        status,
                        msg,
                    )

    def _pin_started_arena(self, arena: dict[str, Any]) -> bool:
        tid = str(arena.get("id") or "")
        team = arena.get("_koi_team")
        name = str(arena.get("fullName") or arena.get("name") or tid)
        ok, status, msg = self.join_arena(tid, team=team, pair_me_asap=True)
        if ok:
            with self._lock:
                self.active_arena_id = tid
                self.active_arena_team = team
                self.active_arena_name = name
            now = self._now()
            self._last_pair_ping_at = now
            self._last_active_status_check_at = now
            tournament_logger.info(
                "Koi active in started bot arena %s (%s%s); refreshing pairMeAsap every %ds",
                tid,
                name,
                f", team={team}" if team else "",
                self.config.pair_keepalive_s,
            )
            return True
        if status in (401, 403):
            self.check_token_scopes(force=True)
        elif status == 400:
            self.skipped_tournaments.add(tid)
            tournament_logger.info("Koi skipped bot arena %s (%s): %s", tid, name, msg)
        return False

    def tick(self) -> None:
        """Run one non-blocking heartbeat + periodic tournament scan step."""
        if not self.config.enabled:
            return
        now = self._now()
        if now < self._rate_limit_until:
            return

        if self.has_active_tournament and self.has_tournament_write:
            self._refresh_active_arena()

        if self._last_poll_at != 0.0 and (now - self._last_poll_at) < self.config.poll_interval_s:
            return
        self._last_poll_at = now

        self.check_token_scopes()
        teams = self.sync_teams()
        if not self.has_tournament_write or not teams:
            return

        arenas, swiss_list = self.discover_candidates(teams)

        # 1. Join eligible upcoming (`created`) Arenas once (without pairMeAsap).
        started_arenas: list[dict[str, Any]] = []
        for arena in arenas:
            tid = str(arena.get("id") or "")
            if arena.get("isStarted"):
                started_arenas.append(arena)
                continue
            if tid in self.joined_arenas:
                continue
            team = arena.get("_koi_team")
            name = str(arena.get("fullName") or arena.get("name") or tid)
            ok, status, msg = self.join_arena(tid, team=team, pair_me_asap=False)
            if ok:
                tournament_logger.info(
                    "Koi registered for upcoming bot arena %s (%s%s)",
                    tid,
                    name,
                    f", team={team}" if team else "",
                )
            elif status in (401, 403):
                self.check_token_scopes(force=True)
                return
            elif status == 400:
                self.skipped_tournaments.add(tid)
                tournament_logger.info("Koi skipped upcoming arena %s (%s): %s", tid, name, msg)

        # 2. Pin at most ONE started Arena at a time so Lichess never withdraws
        #    us from one active Arena by joining another.
        if not self.has_active_tournament and started_arenas:
            started_arenas.sort(
                key=lambda a: (
                    0 if str(a.get("id") or "") in self.joined_arenas else 1,
                    int(a.get("secondsToFinish") or 10**9),
                    -int(a.get("nbPlayers") or 0),
                )
            )
            for candidate in started_arenas:
                if self._pin_started_arena(candidate):
                    break

        # 3. Join eligible Swiss tournaments (round pairings are server-driven).
        for swiss in swiss_list:
            sid = str(swiss.get("id") or "")
            if not sid or sid in self.joined_swiss:
                continue
            name = str(swiss.get("name") or sid)
            ok, status, msg = self.join_swiss(sid)
            if ok:
                tournament_logger.info("Koi registered for bot Swiss tournament %s (%s)", sid, name)
            elif status in (401, 403):
                self.check_token_scopes(force=True)
                return
            elif status == 400:
                self.skipped_tournaments.add(sid)
                tournament_logger.info("Koi skipped Swiss %s (%s): %s", sid, name, msg)

    def start_background(self) -> None:
        if not self.config.enabled or self._thread is not None:
            return
        self._stop_event.clear()

        def _loop() -> None:
            tournament_logger.info(
                "Koi bot tournament monitor active (teams=%s, swiss=%s, poll=%ds, pair_keepalive=%ds)",
                ",".join(self.config.teams) or "joined-only",
                self.config.include_swiss,
                self.config.poll_interval_s,
                self.config.pair_keepalive_s,
            )
            while not self._stop_event.is_set():
                try:
                    self.tick()
                except Exception as exc:
                    tournament_logger.warning("Koi tournament poll error: %s", exc)
                sleep_s = 15.0 if self.has_active_tournament else min(30.0, float(self.config.poll_interval_s))
                self._stop_event.wait(sleep_s)

        self._thread = threading.Thread(target=_loop, name="koi-tournaments", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


REALTIME_BOT_SPEEDS: tuple[str, ...] = ("bullet", "blitz", "rapid", "classical")
_SPEED_PRIORITY: dict[str, int] = {
    "classical": 4,
    "rapid": 3,
    "blitz": 2,
    "bullet": 1,
}
_NON_QUOTA_GAME_SOURCES: frozenset[str] = frozenset({"arena", "swiss"})


@dataclass(frozen=True)
class BotQuotaConfig:
    """Dynamic bot-vs-bot time-control pacing against Lichess's 24h challenge limit."""

    enabled: bool = True
    daily_limit: int = 100
    window_s: int = 86_400
    moderate_at: int = 50
    conserve_at: int = 70
    critical_at: int = 85
    sync_interval_s: int = 300


@dataclass(frozen=True)
class BotQuotaStatus:
    """Snapshot of rolling 24h bot-vs-bot challenge quota usage and pacing tier."""

    used: int
    limit: int
    tier: str
    allowed_bot_speeds: tuple[str, ...]
    next_expiry_in_s: float | None
    speed_breakdown: dict[str, int]
    rate_limited: bool = False


def build_quota_config_from_env() -> BotQuotaConfig:
    """Read dynamic bot-vs-bot quota pacing settings from environment variables."""
    daily_limit = _env_int("KOI_BOT_QUOTA_DAILY_LIMIT", 100, minimum=1)
    moderate_at = min(daily_limit, _env_int("KOI_BOT_QUOTA_MODERATE_AT", 50, minimum=1))
    conserve_at = min(
        daily_limit, max(moderate_at, _env_int("KOI_BOT_QUOTA_CONSERVE_AT", 70, minimum=1))
    )
    critical_at = min(
        daily_limit, max(conserve_at, _env_int("KOI_BOT_QUOTA_CRITICAL_AT", 85, minimum=1))
    )
    sync_interval_s = _env_int("KOI_BOT_QUOTA_SYNC_S", 300, minimum=30)
    return BotQuotaConfig(
        enabled=_env_bool("KOI_BOT_QUOTA_PACING", True),
        daily_limit=daily_limit,
        moderate_at=moderate_at,
        conserve_at=conserve_at,
        critical_at=critical_at,
        sync_interval_s=sync_interval_s,
    )


def speed_priority(speed: str | None) -> int:
    """Return descending preference score favoring slower real-time time controls."""
    if not speed:
        return 0
    return _SPEED_PRIORITY.get(str(speed).strip().lower(), 0)


def _tier_and_allowed_speeds(
    effective_used: int,
    config: BotQuotaConfig,
) -> tuple[str, tuple[str, ...]]:
    if not config.enabled or effective_used < config.moderate_at:
        return ("normal", REALTIME_BOT_SPEEDS)
    if effective_used < config.conserve_at:
        return ("moderate", ("blitz", "rapid", "classical"))
    if effective_used < config.critical_at:
        return ("conserve", ("rapid", "classical"))
    return ("critical", ("classical",))


def build_effective_matchmaking_config(base_cfg: Any, status: BotQuotaStatus) -> Any:
    """Return a shallow-cloned matchmaking config scaled to ``status.tier``.

    - ``normal``: returns ``base_cfg`` untouched.
    - ``moderate``: drops ``bullet`` (long blitz / rapid / classical).
    - ``conserve``: drops ``bullet`` and ``blitz`` (2/3 classical, 1/3 long rapid).
    - ``critical``: ``classical`` only (30+15, 30+20, 45+15, 45+20).
    """
    if status.tier == "normal":
        return base_cfg

    if status.tier == "moderate":
        patch: dict[str, Any] = {
            "challenge_initial_time": [300],
            "challenge_increment": [2, 3],
            "overrides": {
                "rapid": {
                    "challenge_initial_time": [600, 900],
                    "challenge_increment": [5, 10],
                },
                "classical": {
                    "challenge_initial_time": [1800],
                    "challenge_increment": [15, 20],
                },
            },
        }
    elif status.tier == "conserve":
        patch = {
            "challenge_initial_time": [600, 900],
            "challenge_increment": [5, 10],
            "overrides": {
                "classical": {
                    "challenge_initial_time": [1800],
                    "challenge_increment": [15, 20],
                },
                "classical_long": {
                    "challenge_initial_time": [1800, 2700],
                    "challenge_increment": [15, 20],
                },
            },
        }
    else:
        patch = {
            "challenge_initial_time": [1800, 2700],
            "challenge_increment": [15, 20],
            "overrides": {},
        }

    raw_dict = getattr(base_cfg, "config", None)
    if isinstance(raw_dict, dict):
        merged = dict(raw_dict)
        merged.update(patch)
        return type(base_cfg)(merged)
    if isinstance(base_cfg, dict):
        merged = dict(base_cfg)
        merged.update(patch)
        return merged
    return base_cfg


def _is_bot_vs_bot_challenge_game(game: dict[str, Any]) -> bool:
    source = str(game.get("source") or "").strip().lower()
    if source in _NON_QUOTA_GAME_SOURCES:
        return False
    players = game.get("players")
    if not isinstance(players, dict):
        return False
    for color in ("white", "black"):
        side = players.get(color)
        if not isinstance(side, dict):
            return False
        user = side.get("user")
        if not isinstance(user, dict):
            return False
        if str(user.get("title") or "").upper() != "BOT":
            return False
    return True


def _format_duration_s(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class BotQuotaTracker:
    """Tracks rolling 24h bot-vs-bot challenge games to pace time controls.

    Counts only non-tournament (``source not in ("arena", "swiss")``) games
    between two ``BOT`` accounts against Lichess's rolling 24-hour
    ``bot.vsBot.day`` quota (100/day). Human games and Arena/Swiss tournament
    games are excluded.
    """

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        username: str,
        config: BotQuotaConfig | None = None,
        request_fn: Callable[..., tuple[int, str, dict[str, str]]] | None = None,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token.strip()
        self.username = username.strip()
        self.config = config or BotQuotaConfig()
        self._request = request_fn or _default_http_request
        self._now = now_fn or time.time

        self._lock = threading.Lock()
        self._games: dict[str, tuple[float, str]] = {}
        self._local_games: dict[str, tuple[float, str]] = {}
        self._last_sync_at = 0.0
        self._http_backoff_until = 0.0
        self._rate_limited_until = 0.0
        self._last_logged_tier: str | None = None

    def _prune_locked(self, now: float) -> None:
        cutoff = now - float(self.config.window_s)
        expired = [gid for gid, (ts, _) in self._games.items() if ts <= cutoff]
        for gid in expired:
            self._games.pop(gid, None)
        expired_local = [gid for gid, (ts, _) in self._local_games.items() if ts <= cutoff]
        for gid in expired_local:
            self._local_games.pop(gid, None)

    def record_bot_game(
        self,
        game_id: str,
        *,
        speed: str = "",
        timestamp_s: float | None = None,
    ) -> None:
        """Record a newly started/accepted non-tournament bot-vs-bot game immediately."""
        gid = str(game_id or "").strip()
        if not gid:
            return
        now = self._now() if timestamp_s is None else float(timestamp_s)
        norm_speed = str(speed or "").strip().lower() or "unknown"
        with self._lock:
            self._prune_locked(now)
            if gid not in self._games:
                self._games[gid] = (now, norm_speed)
            self._local_games[gid] = (now, norm_speed)
        self._maybe_log_tier_change()

    def note_rate_limited(self, retry_after_s: float = 600.0) -> None:
        """Escalate to critical pacing when Lichess signals ``bot_is_rate_limited``."""
        now = self._now()
        duration = max(60.0, min(86_400.0, float(retry_after_s)))
        with self._lock:
            self._rate_limited_until = max(self._rate_limited_until, now + duration)
        self._maybe_log_tier_change()

    def sync_from_lichess(self, *, force: bool = False) -> bool:
        """Refresh rolling 24h bot-vs-bot games from Lichess's NDJSON games API."""
        if not self.config.enabled or not self.username:
            return False
        now = self._now()
        with self._lock:
            if not force:
                if now < self._http_backoff_until:
                    return False
                if self._last_sync_at > 0.0 and (now - self._last_sync_at) < self.config.sync_interval_s:
                    return False
            self._last_sync_at = now

        since_ms = max(0, int((now - float(self.config.window_s)) * 1000))
        url = (
            f"{self.base_url}/api/games/user/{urllib.parse.quote(self.username)}"
            f"?since={since_ms}&moves=false&ongoing=true"
        )
        headers = {
            "Accept": "application/x-ndjson",
            "User-Agent": "koi-lichess-bot-quota-pacer",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        status_code, body, resp_headers = self._request(
            "GET",
            url,
            headers=headers,
            timeout=15.0,
        )
        if status_code == 429:
            retry_after = 120.0
            raw = resp_headers.get("retry-after")
            if raw:
                try:
                    retry_after = max(30.0, min(600.0, float(raw)))
                except ValueError:
                    pass
            with self._lock:
                self._http_backoff_until = max(self._http_backoff_until, now + retry_after)
            quota_logger.warning("Koi quota sync rate-limited (HTTP 429); backing off %.0fs", retry_after)
            return False
        if status_code != 200:
            quota_logger.debug("Koi quota sync returned HTTP %d; keeping cached count", status_code)
            return False

        cutoff = now - float(self.config.window_s)
        synced: dict[str, tuple[float, str]] = {}
        for game in _parse_ndjson(body):
            if not _is_bot_vs_bot_challenge_game(game):
                continue
            gid = str(game.get("id") or "").strip()
            ts = parse_timestamp_s(game.get("createdAt"))
            if not gid or ts is None or ts <= cutoff:
                continue
            spd = str(game.get("speed") or "").strip().lower()
            if not spd:
                spd = classify_clock_perf(game.get("clock"), game.get("perf")) or "unknown"
            synced[gid] = (ts, spd)

        with self._lock:
            self._prune_locked(now)
            # Keep locally recorded in-flight games from the last 180 s until
            # Lichess's export stream indexes them.
            recent_cutoff = now - 180.0
            for gid, (ts, spd) in list(self._local_games.items()):
                if gid in synced:
                    self._local_games.pop(gid, None)
                elif ts >= recent_cutoff:
                    synced[gid] = (ts, spd)
            self._games = synced
        self._maybe_log_tier_change()
        return True

    def status(self) -> BotQuotaStatus:
        """Compute current rolling 24h usage, tier, allowed bot speeds, and next expiry."""
        now = self._now()
        with self._lock:
            self._prune_locked(now)
            used = len(self._games)
            rate_limited = now < self._rate_limited_until
            breakdown: dict[str, int] = {}
            oldest_ts: float | None = None
            for ts, spd in self._games.values():
                breakdown[spd] = breakdown.get(spd, 0) + 1
                if oldest_ts is None or ts < oldest_ts:
                    oldest_ts = ts
        effective_used = max(used, self.config.daily_limit) if rate_limited else used
        tier, allowed = _tier_and_allowed_speeds(effective_used, self.config)
        next_expiry = (
            max(0.0, (oldest_ts + float(self.config.window_s)) - now)
            if oldest_ts is not None
            else None
        )
        return BotQuotaStatus(
            used=used,
            limit=self.config.daily_limit,
            tier=tier,
            allowed_bot_speeds=allowed,
            next_expiry_in_s=next_expiry,
            speed_breakdown=breakdown,
            rate_limited=rate_limited,
        )

    def is_bot_challenge_allowed(
        self,
        speed: str | None,
        status: BotQuotaStatus | None = None,
    ) -> bool:
        """True when an incoming BOT challenge of ``speed`` is permitted under current quota."""
        norm = str(speed or "").strip().lower()
        if norm not in REALTIME_BOT_SPEEDS:
            return True
        st = status if status is not None else self.status()
        return norm in st.allowed_bot_speeds

    def _maybe_log_tier_change(self) -> None:
        st = self.status()
        with self._lock:
            if st.tier == self._last_logged_tier:
                return
            self._last_logged_tier = st.tier
        quota_logger.info(
            "Koi bot-vs-bot quota pacing: tier=%s (%d/%d in rolling 24h%s) -> allowed bot speeds=%s (humans always allowed)",
            st.tier,
            st.used,
            st.limit,
            ", rate-limited" if st.rate_limited else "",
            ",".join(st.allowed_bot_speeds),
        )


_ACTIVE_QUOTA_TRACKER: BotQuotaTracker | None = None


def get_active_quota_tracker() -> BotQuotaTracker | None:
    """Return the process-wide ``BotQuotaTracker`` installed by ``Matchmaking``."""
    return _ACTIVE_QUOTA_TRACKER


_KNOWN_BOT_NAMES_LOWER: set[str] = set()


def _register_known_bot_username(name: str) -> None:
    """Record ``name`` in both local tracking and upstream ``model.Player.bot_names``."""
    if not name or not isinstance(name, str):
        return
    bare = name.split()[-1].strip()
    if not bare:
        return
    _KNOWN_BOT_NAMES_LOWER.add(bare.lower())
    try:
        from lib import model

        model.Player.bot_names.add(bare)
    except Exception:
        pass


def _is_known_bot_username(name: str) -> bool:
    if not name or not isinstance(name, str):
        return False
    if name.startswith("BOT "):
        return True
    bare = name.split()[-1].strip()
    if bare.lower() in _KNOWN_BOT_NAMES_LOWER:
        return True
    try:
        from lib import model

        return bool(model.Player.is_bot_name(name) or model.Player.is_bot_name(bare))
    except Exception:
        return False


def _count_known_bot_games(active_games: dict[str, str]) -> int:
    return sum(
        1
        for name in active_games.values()
        if isinstance(name, str) and _is_known_bot_username(name)
    )


def _extract_retry_after_s(raw: Any, default: float = 600.0) -> float:
    if isinstance(raw, datetime.timedelta):
        secs = raw.total_seconds()
        return secs if secs > 0 else default
    if isinstance(raw, (int, float)):
        return float(raw) if raw > 0 else default
    return default


def _extract_challenge_speed(challenge_data: dict[str, Any]) -> str:
    raw = str(challenge_data.get("speed") or "").strip().lower()
    if raw:
        return raw
    tc = challenge_data.get("timeControl")
    perf = challenge_data.get("perf")
    return classify_clock_perf(tc, perf) or ""


def install_lichess_bot_quota_challenge_hook(
    lichess_bot_module: Any,
    *,
    tracker_getter: Callable[[], BotQuotaTracker | None] | None = None,
) -> None:
    """Hook incoming challenge handling to preserve bot-vs-bot daily quota.

    - Declines fast incoming ``BOT`` challenges with ``reason="tooFast"`` when
      rolling 24h bot-vs-bot quota crosses configured thresholds.
    - Never restricts or reorders human challenges behind bots.
    - Stably prefers slower bot challenges in ``challenge_queue`` under quota
      pressure and records newly accepted bot challenges immediately.
    """
    if getattr(lichess_bot_module, "_koi_quota_challenge_hook_installed", False):
        return

    get_tracker = tracker_getter or get_active_quota_tracker
    orig_handle_challenge = lichess_bot_module.handle_challenge
    orig_sort_challenges = lichess_bot_module.sort_challenges
    orig_accept_challenges = lichess_bot_module.accept_challenges

    def _handle_challenge(
        event: Any,
        li: Any,
        challenge_queue: Any,
        challenge_config: Any,
        user_profile: Any,
        recent_bot_challenges: Any,
        online_block_list: Any,
    ) -> Any:
        tracker = get_tracker()
        if tracker is not None and tracker.config.enabled and isinstance(event, dict):
            ch = event.get("challenge")
            if isinstance(ch, dict):
                challenger = ch.get("challenger") or {}
                challenger_name = str(challenger.get("name") or challenger.get("id") or "")
                my_name = (
                    str(user_profile.get("username") or user_profile.get("id") or "")
                    if isinstance(user_profile, dict)
                    else ""
                )
                from_self = bool(
                    challenger_name and my_name and challenger_name.lower() == my_name.lower()
                )
                is_bot = str(challenger.get("title") or "").upper() == "BOT"
                if is_bot and not from_self:
                    try:
                        tracker.sync_from_lichess()
                    except Exception:
                        pass
                    speed = _extract_challenge_speed(ch)
                    st = tracker.status()
                    if not tracker.is_bot_challenge_allowed(speed, st):
                        cid = str(ch.get("id") or "")
                        quota_logger.info(
                            "Koi quota pacer (%s, %d/%d in 24h): declining %s challenge %s from BOT %s "
                            "(tooFast; allowed=%s)",
                            st.tier,
                            st.used,
                            st.limit,
                            speed,
                            cid,
                            challenger_name or "unknown",
                            ",".join(st.allowed_bot_speeds),
                        )
                        if cid and hasattr(li, "decline_challenge"):
                            li.decline_challenge(cid, reason="tooFast")
                        return None
        return orig_handle_challenge(
            event,
            li,
            challenge_queue,
            challenge_config,
            user_profile,
            recent_bot_challenges,
            online_block_list,
        )

    def _sort_challenges(challenge_queue: Any, challenge_config: Any) -> Any:
        result = orig_sort_challenges(challenge_queue, challenge_config)
        tracker = get_tracker()
        if tracker is not None and tracker.config.enabled:
            st = tracker.status()
            if st.tier != "normal":
                items = list(challenge_queue)
                bot_indices = [
                    idx
                    for idx, ch in enumerate(items)
                    if getattr(getattr(ch, "challenger", None), "is_bot", False)
                ]
                if len(bot_indices) > 1:
                    bot_items = [items[idx] for idx in bot_indices]
                    # Stably sort queued bot challenges slower-first while leaving
                    # every human challenge at its exact original queue position.
                    bot_items.sort(
                        key=lambda ch: speed_priority(getattr(ch, "speed", None)),
                        reverse=True,
                    )
                    for idx, bot_ch in zip(bot_indices, bot_items):
                        items[idx] = bot_ch
                    challenge_queue[:] = items
        return result

    def _accept_challenges(
        li: Any,
        challenge_queue: Any,
        active_games: dict[str, str],
        max_games: int,
        max_bot_games: int,
    ) -> Any:
        tracker = get_tracker()
        if tracker is not None and tracker.config.enabled:
            st = tracker.status()
            if st.tier != "normal":
                items = list(challenge_queue)
                kept: list[Any] = []
                declined_any = False
                for ch in items:
                    from_self = bool(getattr(ch, "from_self", False))
                    is_bot = bool(getattr(getattr(ch, "challenger", None), "is_bot", False))
                    speed = str(getattr(ch, "speed", "") or "").strip().lower()
                    if is_bot and not from_self and not tracker.is_bot_challenge_allowed(speed, st):
                        cid = str(getattr(ch, "id", "") or "")
                        quota_logger.info(
                            "Koi quota pacer (%s, %d/%d in 24h): declining queued %s challenge %s (tooFast)",
                            st.tier,
                            st.used,
                            st.limit,
                            speed,
                            cid,
                        )
                        if cid and hasattr(li, "decline_challenge"):
                            try:
                                li.decline_challenge(cid, reason="tooFast")
                            except Exception:
                                pass
                        declined_any = True
                        continue
                    kept.append(ch)
                if declined_any:
                    challenge_queue[:] = kept

        # Upstream accept_challenges breaks on the first bot when bot slots are
        # full. When bot slots are full (or max_bot_games == 0), stably bubble
        # human challenges ahead of bots so humans are never stranded behind
        # queued bot challenges.
        if _count_known_bot_games(active_games) >= max_bot_games:
            items = list(challenge_queue)
            humans = [
                ch
                for ch in items
                if not getattr(ch, "from_self", False)
                and not getattr(getattr(ch, "challenger", None), "is_bot", False)
            ]
            if humans:
                others = [ch for ch in items if ch not in humans]
                reordered = humans + others
                if reordered != items:
                    challenge_queue[:] = reordered

        queued_bot_speeds: dict[str, str] = {}
        queued_bot_names: dict[str, str] = {}
        for ch in list(challenge_queue):
            if not getattr(ch, "from_self", False) and getattr(
                getattr(ch, "challenger", None), "is_bot", False
            ):
                cid = str(getattr(ch, "id", "") or "")
                if cid:
                    queued_bot_speeds[cid] = str(getattr(ch, "speed", "") or "").strip().lower()
                    cname = str(getattr(getattr(ch, "challenger", None), "name", "") or "")
                    if cname:
                        queued_bot_names[cid] = cname
        before_ids = set(active_games.keys())
        result = orig_accept_challenges(li, challenge_queue, active_games, max_games, max_bot_games)
        for gid in set(active_games.keys()) - before_ids:
            if gid in queued_bot_names:
                _register_known_bot_username(queued_bot_names[gid])
            if tracker is not None and tracker.config.enabled and gid in queued_bot_speeds:
                tracker.record_bot_game(gid, speed=queued_bot_speeds[gid])
        return result

    lichess_bot_module.handle_challenge = _handle_challenge
    lichess_bot_module.sort_challenges = _sort_challenges
    lichess_bot_module.accept_challenges = _accept_challenges
    lichess_bot_module._koi_quota_challenge_hook_installed = True


def _extract_lichess_credentials(li: Any, user_profile: Any) -> tuple[str, str, str] | None:
    if li is None:
        return None
    base_url = getattr(li, "baseUrl", None)
    header = getattr(li, "header", None)
    if not isinstance(base_url, str) or not base_url.strip() or not isinstance(header, dict):
        return None
    auth = str(header.get("Authorization") or "")
    if not auth.lower().startswith("bearer "):
        return None
    token = auth[7:].strip()
    if not token:
        return None
    username = ""
    if isinstance(user_profile, dict):
        username = str(user_profile.get("id") or user_profile.get("username") or "").strip()
    if not username:
        return None
    return (base_url.strip(), token, username)


def install_lichess_bot_matchmaking_hook(
    matchmaking_module: Any,
    *,
    during_game_wait_s: int | None = None,
    later_cooldown_s: int | None = None,
    tournament_config: KoiTournamentConfig | None = None,
    quota_config: BotQuotaConfig | None = None,
    quota_tracker: BotQuotaTracker | None = None,
) -> None:
    """Allow smooth concurrent outgoing challenges, tournaments, and quota pacing.

    1. Replaces upstream lichess-bot's hardcoded 10-minute ``max_wait_time``
       with ``KOI_BOT_DURING_GAME_WAIT_S`` (default 60 s, matching
       ``min_wait_time``) when ``allow_during_games`` is enabled.
    2. Caps outgoing challenges when ``len(active_games) + len(challenge_queue)``
       reaches ``config.challenge.concurrency`` (reserving one slot while an
       active bot Arena tournament is running).
    3. Excludes currently-active opponents during ``choose_opponent()`` so Koi
       seeks distinct concurrent opponents instead of triggering busy declines.
    4. Shortens temporary ``later`` ("not right now") busy-decline cooldowns
       from 24 hours to ``KOI_BOT_LATER_COOLDOWN_S`` (default 600 s = 10 min)
       so long concurrent runs do not exhaust the online bot pool.
    5. Starts ``KoiTournamentManager`` in the parent lichess-bot process to
       auto-join open bot teams and eligible standard real-time bot Arena/Swiss
       tournaments with ``pairMeAsap=true`` keepalives.
    6. Tracks rolling 24h bot-vs-bot challenge games via ``BotQuotaTracker``
       and dynamically escalates outgoing time controls toward longer pools as
       Lichess's daily ``bot.vsBot.day`` quota approaches.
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
    tour_cfg = (
        tournament_config
        if tournament_config is not None
        else build_tournament_config_from_env()
    )
    q_cfg = (
        quota_config
        if quota_config is not None
        else build_quota_config_from_env()
    )
    orig_init = cls.__init__
    orig_challenge = cls.challenge
    orig_choose_opponent = getattr(cls, "choose_opponent", None)
    orig_accepted_challenge = getattr(cls, "accepted_challenge", None)
    orig_handle_error = getattr(cls, "handle_challenge_error_response", None)
    orig_in_block_list = getattr(cls, "in_block_list", None)
    orig_declined_challenge = getattr(cls, "declined_challenge", None)

    def _init(self: Any, li: Any, config: Any, user_profile: Any) -> None:
        global _ACTIVE_QUOTA_TRACKER
        orig_init(self, li, config, user_profile)
        self._koi_active_opponents: set[str] = set()
        self._koi_tournament_manager: KoiTournamentManager | None = None
        self._koi_quota_tracker: BotQuotaTracker | None = None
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
        creds = _extract_lichess_credentials(li, user_profile)
        if tour_cfg.enabled and creds is not None:
            base_url, token, username = creds
            mgr = KoiTournamentManager(
                base_url=base_url,
                token=token,
                username=username,
                config=tour_cfg,
            )
            self._koi_tournament_manager = mgr
            mgr.start_background()
        if quota_tracker is not None:
            self._koi_quota_tracker = quota_tracker
            _ACTIVE_QUOTA_TRACKER = quota_tracker
        elif q_cfg.enabled and creds is not None:
            base_url, token, username = creds
            tracker = BotQuotaTracker(
                base_url=base_url,
                token=token,
                username=username,
                config=q_cfg,
            )
            self._koi_quota_tracker = tracker
            _ACTIVE_QUOTA_TRACKER = tracker
            try:
                tracker.sync_from_lichess(force=True)
            except Exception as exc:
                quota_logger.warning("Koi initial quota sync failed: %s", exc)

    def _challenge(
        self: Any,
        active_games: dict[str, str],
        challenge_queue: Any,
        max_bot_games: int,
    ) -> Any:
        total_cap = getattr(self, "_koi_max_games", None)
        mgr = getattr(self, "_koi_tournament_manager", None)
        reserve = 1 if (mgr is not None and mgr.has_active_tournament) else 0
        if total_cap is not None:
            effective_total_cap = max(1, total_cap - reserve)
            if (len(active_games) + len(challenge_queue)) >= effective_total_cap:
                return None
        effective_max_bot = max(0, int(max_bot_games) - reserve) if max_bot_games > 0 else 0
        if effective_max_bot <= 0:
            return None
        if _count_known_bot_games(active_games) >= effective_max_bot:
            return None
        self._koi_active_opponents = {
            name.split()[-1].lower()
            for name in active_games.values()
            if isinstance(name, str) and name.strip()
        }
        try:
            return orig_challenge(self, active_games, challenge_queue, effective_max_bot)
        finally:
            self._koi_active_opponents = set()

    cls.__init__ = _init
    cls.challenge = _challenge
    if callable(orig_choose_opponent):
        def _choose_opponent(self: Any) -> Any:
            tracker = getattr(self, "_koi_quota_tracker", None)
            if tracker is None or not tracker.config.enabled:
                chosen = orig_choose_opponent(self)
                if isinstance(chosen, tuple) and chosen and isinstance(chosen[0], str) and chosen[0].strip():
                    _register_known_bot_username(chosen[0])
                return chosen
            try:
                tracker.sync_from_lichess()
            except Exception:
                pass
            st = tracker.status()
            orig_cfg = self.matchmaking_cfg
            self.matchmaking_cfg = build_effective_matchmaking_config(orig_cfg, st)
            try:
                chosen = orig_choose_opponent(self)
                if isinstance(chosen, tuple) and chosen and isinstance(chosen[0], str) and chosen[0].strip():
                    _register_known_bot_username(chosen[0])
                return chosen
            finally:
                self.matchmaking_cfg = orig_cfg
        cls.choose_opponent = _choose_opponent
    if callable(orig_accepted_challenge):
        def _accepted_challenge(self: Any, event: Any, active_games: dict[str, str]) -> Any:
            pending_id = getattr(self, "challenge_id", None)
            result = orig_accepted_challenge(self, event, active_games)
            tracker = getattr(self, "_koi_quota_tracker", None)
            if isinstance(event, dict):
                game = event.get("game")
                if isinstance(game, dict):
                    gid = str(game.get("id") or "").strip()
                    source = str(game.get("source") or "").strip().lower()
                    opp = game.get("opponent") if isinstance(game.get("opponent"), dict) else {}
                    opp_title = str(opp.get("title") or "").upper()
                    opp_name = str(opp.get("username") or opp.get("id") or "")
                    is_bot_game = (
                        bool(pending_id and gid == pending_id)
                        or opp_title == "BOT"
                        or _is_known_bot_username(opp_name)
                    )
                    # Register confirmed bot opponents (including outgoing
                    # matchmaking games) so Player.count_bot_games accurately
                    # protects games_reserved_for_humans.
                    if is_bot_game:
                        _register_known_bot_username(opp_name)
                    if (
                        tracker is not None
                        and tracker.config.enabled
                        and gid
                        and source not in _NON_QUOTA_GAME_SOURCES
                        and is_bot_game
                    ):
                        spd = str(game.get("speed") or "").strip().lower()
                        tracker.record_bot_game(gid, speed=spd)
            return result
        cls.accepted_challenge = _accepted_challenge
    if callable(orig_handle_error):
        def _handle_challenge_error_response(self: Any, response: Any, username: str) -> Any:
            result = orig_handle_error(self, response, username)
            tracker = getattr(self, "_koi_quota_tracker", None)
            if (
                tracker is not None
                and tracker.config.enabled
                and isinstance(response, dict)
                and response.get("bot_is_rate_limited")
            ):
                retry_s = _extract_retry_after_s(response.get("rate_limit_timeout"))
                tracker.note_rate_limited(retry_s)
            return result
        cls.handle_challenge_error_response = _handle_challenge_error_response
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
    from lib import engine_wrapper, lichess_bot, matchmaking

    install_lichess_bot_draw_hook(engine_wrapper)
    install_lichess_bot_matchmaking_hook(matchmaking)
    install_lichess_bot_quota_challenge_hook(lichess_bot)


def _fetch_account_username(base_url: str, token: str) -> str:
    status, body, _ = _default_http_request(
        "GET",
        f"{base_url.rstrip('/')}/api/account",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        timeout=15.0,
    )
    if status != 200:
        return ""
    try:
        data = json.loads(body)
        return str(data.get("id") or data.get("username") or "").strip()
    except json.JSONDecodeError:
        return ""


def _run_koi_cli(argv: list[str]) -> int:
    """Standalone CLI for koi-bot.sh tournament, quota, and team management commands."""
    if not argv:
        print(
            "usage: koi_draw_policy.py --koi-cli <tournaments|join-team|join-tournament|quota|check-token> [args...]",
            file=sys.stderr,
        )
        return 2
    subcmd = argv[0]
    rest = argv[1:]
    token_path = pathlib.Path(
        os.environ.get("KOI_BOT_TOKEN_FILE")
        or os.path.join(os.path.expanduser("~"), "koi-bot", "token")
    )
    if not token_path.is_file():
        print(f"error: token file not found: {token_path}", file=sys.stderr)
        return 1
    token = token_path.read_text(encoding="utf-8").strip()
    if not token:
        print(f"error: token file is empty: {token_path}", file=sys.stderr)
        return 1
    base_url = os.environ.get("KOI_BOT_URL", "https://lichess.org").rstrip("/")
    username = _fetch_account_username(base_url, token)
    cfg = build_tournament_config_from_env()
    mgr = KoiTournamentManager(base_url=base_url, token=token, username=username, config=cfg)

    if subcmd == "check-token":
        scopes = mgr.check_token_scopes(force=True)
        print(f"account: {username or 'unknown'}")
        print(f"scopes:  {','.join(sorted(scopes)) if scopes else 'unknown'}")
        print(f"tournaments_ready: {'yes' if mgr.has_tournament_write else 'no (missing tournament:write)'}")
        return 0

    if subcmd == "join-team":
        if not rest:
            print("usage: join-team <team-id> [--password PW] [--message MSG]", file=sys.stderr)
            return 2
        team_id = rest[0]
        password = None
        message = None
        i = 1
        while i < len(rest):
            if rest[i] == "--password" and i + 1 < len(rest):
                password = rest[i + 1]
                i += 2
            elif rest[i] == "--message" and i + 1 < len(rest):
                message = rest[i + 1]
                i += 2
            else:
                i += 1
        ok, msg = mgr.join_team(team_id, password=password, message=message)
        print(f"join-team {team_id}: {'OK' if ok else 'FAILED'} ({msg})")
        return 0 if ok else 1

    if subcmd == "join-tournament":
        if not rest:
            print("usage: join-tournament <id-or-url> [--team TEAM] [--password PW] [--swiss] [--pair]", file=sys.stderr)
            return 2
        raw_id = rest[0]
        default_kind = "arena"
        team = None
        password = None
        pair = False
        i = 1
        while i < len(rest):
            if rest[i] == "--team" and i + 1 < len(rest):
                team = rest[i + 1]
                i += 2
            elif rest[i] == "--password" and i + 1 < len(rest):
                password = rest[i + 1]
                i += 2
            elif rest[i] == "--swiss":
                default_kind = "swiss"
                i += 1
            elif rest[i] == "--pair":
                pair = True
                i += 1
            else:
                i += 1
        kind, tid = parse_tournament_identifier(raw_id, default_kind=default_kind)
        if kind == "swiss":
            ok, status, msg = mgr.join_swiss(tid, password=password)
        else:
            if team is None:
                detail = mgr.fetch_arena_detail(tid)
                if detail is not None:
                    joined = mgr.fetch_joined_teams()
                    _, inferred_team, _ = mgr.evaluate_arena_detail(detail, joined)
                    team = inferred_team
            ok, status, msg = mgr.join_arena(tid, team=team, password=password, pair_me_asap=pair)
        print(f"join-{kind} {tid}: {'OK' if ok else f'FAILED (HTTP {status}: {msg})'}")
        return 0 if ok else 1

    if subcmd == "quota":
        q_cfg = build_quota_config_from_env()
        tracker = BotQuotaTracker(
            base_url=base_url,
            token=token,
            username=username,
            config=q_cfg,
        )
        synced = tracker.sync_from_lichess(force=True)
        st = tracker.status()
        ordered_speeds = [
            f"{spd}={st.speed_breakdown[spd]}"
            for spd in REALTIME_BOT_SPEEDS
            if spd in st.speed_breakdown
        ]
        for spd, count in sorted(st.speed_breakdown.items()):
            if spd not in REALTIME_BOT_SPEEDS:
                ordered_speeds.append(f"{spd}={count}")
        print(f"account:            {username or 'unknown'}")
        print(
            f"quota_pacing:       {'enabled' if q_cfg.enabled else 'disabled'} "
            f"(moderate>={q_cfg.moderate_at}, conserve>={q_cfg.conserve_at}, "
            f"critical>={q_cfg.critical_at}, limit={q_cfg.daily_limit})"
        )
        print(
            f"rolling_24h_bot:    {st.used} / {st.limit} "
            f"(synced={'yes' if synced else 'no'})"
        )
        print(f"active_tier:        {st.tier}")
        print(f"allowed_bot_speeds: {','.join(st.allowed_bot_speeds)}")
        print("human_challenges:   always allowed (all real-time pools)")
        print(f"breakdown_24h:      {', '.join(ordered_speeds) if ordered_speeds else 'none'}")
        print(f"next_slot_frees_in: {_format_duration_s(st.next_expiry_in_s)}")
        return 0

    if subcmd == "tournaments":
        scopes = mgr.check_token_scopes(force=True)
        teams = mgr.fetch_joined_teams()
        print(f"account:            {username or 'unknown'}")
        print(f"token_scopes:       {','.join(sorted(scopes)) if scopes else 'unknown'}")
        print(f"auto_join_ready:    {'yes' if mgr.has_tournament_write else 'no (missing tournament:write scope)'}")
        print(f"configured_teams:   {','.join(cfg.teams) or 'none'}")
        print(f"joined_teams ({len(teams)}):   {','.join(sorted(teams)) or 'none'}")
        scan_teams = teams or set(cfg.teams)
        arenas, swiss_list = mgr.discover_candidates(scan_teams)
        print(f"eligible_arenas:    {len(arenas)}")
        for a in arenas:
            state = "STARTED" if a.get("isStarted") else "UPCOMING"
            perf = classify_clock_perf(a.get("clock"), a.get("perf")) or "?"
            team_note = f" team={a['_koi_team']}" if a.get("_koi_team") else ""
            print(
                f"  [{state}] {a.get('id')} | {a.get('fullName')} | {perf} | "
                f"starts={a.get('startsAt')} | players={a.get('nbPlayers')}{team_note}"
            )
        print(f"eligible_swiss:     {len(swiss_list)}")
        for s in swiss_list:
            perf = classify_clock_perf(s.get("clock"), s.get("perf")) or "?"
            print(f"  [{s.get('status')}] {s.get('id')} | {s.get('name')} | {perf} | starts={s.get('startsAt')}")
        return 0

    print(f"error: unknown command: {subcmd}", file=sys.stderr)
    return 2


# Executed in both the parent process and every multiprocessing "spawn" worker
# when launched by koi-bot.sh.  Importing this module in tests leaves it inert.
if os.environ.get("KOI_BOT_ENABLE_DRAW_HOOK") == "1":
    _activate_hook_for_lichess_bot()


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--koi-cli":
        raise SystemExit(_run_koi_cli(sys.argv[2:]))
    os.environ["KOI_BOT_ENABLE_DRAW_HOOK"] = "1"
    _activate_hook_for_lichess_bot()
    from lib.lichess_bot import start_program

    start_program()


if __name__ == "__main__":
    main()
