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
