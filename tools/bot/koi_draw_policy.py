#!/usr/bin/env python3
"""Koi-aware unavoidable-draw offer policy and lichess-bot launcher wrapper.

Standard UCI has no ``offer draw`` command, and lichess-bot's built-in
``draw_or_resign`` filter compares ``abs(score) <= offer_draw_score`` which
breaks under Koi's ``Contempt`` (where search-proven draws score ``-Contempt``,
e.g. ``-50 cp``) and ignores both Koi's exact Syzygy ``wdl 0 1000 0`` output
and forced middlegame perpetual-check PVs.

Running ``lichess-bot`` through this launcher keeps the upstream
``lichess-bot`` git clone completely unmodified while teaching every spawned
game worker to offer (or immediately accept) a draw whenever Koi determines
that a draw is unavoidable:

1. **Syzygy tablebase draw** — ``tbhits > 0``, exact ``wdl 0 1000 0``, and
   ``cp <= 0`` (drawn or blessed-loss; never offers on a cursed win).
2. **Search-proven forced draw in Koi's PV** — ``depth >= 8``, exact draw score
   (``-Contempt``), and replaying Koi's principal variation reaches stalemate,
   insufficient material, the 50-move rule, threefold repetition, or a
   search-interior repetition cycle.
3. **Consecutive exact contempt-draw lock** — when ``Contempt > 0`` and a
   transposition-table cutoff truncates the PV before the repetition ply,
   ``>= 3`` consecutive depth-10+ moves locked at exact ``-Contempt`` with no
   recent irreversible move (``halfmove_clock >= 6``) or ``<= 12`` pieces.
4. **Dead-drawn endgame fortress** — ``<= 10`` pieces, ``halfmove_clock >= 20``
   (10+ full moves without a capture or pawn push), ``depth >= 12``, and
   ``>= 6`` consecutive moves within ``+-10 cp`` of zero (or exact
   ``-Contempt``).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import sys
from typing import Any

logger = logging.getLogger("koi.draw_policy")


@dataclass(frozen=True)
class KoiDrawConfig:
    """Configuration governing when Koi offers or accepts a draw."""

    enabled: bool = True
    contempt_cp: int = 0
    min_pv_draw_depth: int = 8
    min_pv_draw_ply: int = 10
    min_exact_draw_depth: int = 10
    exact_draw_moves: int = 3
    min_endgame_depth: int = 12
    dead_endgame_moves: int = 6
    dead_endgame_pieces: int = 10
    dead_endgame_score_cp: int = 10
    min_endgame_halfmove_clock: int = 20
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


def pv_reaches_rule_draw(board: Any, pv: Any, *, allow_twofold: bool) -> str | None:
    """Replay ``pv`` on a copy of ``board`` and return the rule-draw reason if reached."""
    if not pv:
        return None
    try:
        sim = board.copy(stack=True)
    except TypeError:
        sim = board.copy()
    for ply_in_pv, move in enumerate(pv, start=1):
        try:
            if not sim.is_legal(move):
                break
            sim.push(move)
        except Exception:
            break
        if sim.is_stalemate():
            return "pv_stalemate"
        if sim.is_insufficient_material():
            return "pv_insufficient_material"
        if sim.is_fifty_moves():
            return "pv_fifty_move_rule"
        if sim.is_repetition(3):
            return "pv_threefold_repetition"
        if allow_twofold and ply_in_pv >= 2 and sim.is_repetition(2):
            return "pv_repetition"
    return None


class KoiDrawPolicy:
    """Per-game tracker deciding when Koi considers a draw unavoidable."""

    def __init__(self, config: KoiDrawConfig | None = None) -> None:
        self.config = config or KoiDrawConfig()
        self.exact_draw_streak = 0
        self.dead_endgame_streak = 0
        self.last_offer_ply: int | None = None
        self.offered_syzygy_draw = False

    def reset_streaks(self) -> None:
        self.exact_draw_streak = 0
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
        if not cfg.enabled or getattr(result, "move", None) is None:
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

        if cfg.contempt_cp > 0 and cp == draw_cp and depth >= cfg.min_exact_draw_depth:
            self.exact_draw_streak += 1
        else:
            self.exact_draw_streak = 0

        endgame_draw_score = abs(cp) <= cfg.dead_endgame_score_cp or (
            cfg.contempt_cp > 0 and cp == draw_cp
        )
        if (
            pieces <= cfg.dead_endgame_pieces
            and halfmove >= cfg.min_endgame_halfmove_clock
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
            if pv and pv[0] == result.move:
                reason = pv_reaches_rule_draw(
                    board,
                    pv,
                    allow_twofold=(cfg.contempt_cp > 0 or game_ply >= 20),
                )

        if reason is None and (
            cfg.contempt_cp > 0
            and self.exact_draw_streak >= cfg.exact_draw_moves
            and (halfmove >= 6 or pieces <= 12)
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
        moves = max(1, int(getattr(draw_or_resign, "offer_draw_moves", 6)))
    except (TypeError, ValueError):
        moves = 6
    try:
        pieces = max(2, int(getattr(draw_or_resign, "offer_draw_pieces", 10)))
    except (TypeError, ValueError):
        pieces = 10
    return KoiDrawConfig(
        enabled=enabled,
        contempt_cp=max(0, int(contempt_cp)),
        dead_endgame_moves=moves,
        dead_endgame_pieces=pieces,
    )


def install_lichess_bot_draw_hook(engine_wrapper_module: Any) -> None:
    """Attach Koi's unavoidable-draw policy to ``lib.engine_wrapper.EngineWrapper``."""
    wrapper_cls = engine_wrapper_module.EngineWrapper
    if getattr(wrapper_cls, "_koi_draw_hook_installed", False):
        return

    orig_configure = wrapper_cls.configure
    orig_search = wrapper_cls.search
    orig_offer_draw_or_resign = wrapper_cls.offer_draw_or_resign

    def _configure(self: Any, options: dict[str, Any], game: Any) -> None:
        merged: dict[str, Any] = dict(options) if isinstance(options, dict) else {}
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
        orig_configure(self, options, game)

    def _search(
        self: Any,
        board: Any,
        time_limit: Any,
        ponder: bool,
        draw_offered: bool,
        root_moves: Any,
    ) -> Any:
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
    wrapper_cls._koi_draw_hook_installed = True


def _activate_hook_for_lichess_bot() -> None:
    lichess_dir = os.environ.get("KOI_BOT_LICHESS_DIR") or os.getcwd()
    if lichess_dir and lichess_dir not in sys.path:
        sys.path.insert(0, lichess_dir)
    from lib import engine_wrapper

    install_lichess_bot_draw_hook(engine_wrapper)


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
