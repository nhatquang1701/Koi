"""Tests for tools/bot/koi-bot.sh contract, matchmaking config, and POSIX behavior."""

from __future__ import annotations

import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import types
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "bot"))
import unittest_progress  # noqa: E402,F401
import koi_draw_policy  # noqa: E402

BOT_SCRIPT = REPO_ROOT / "tools" / "bot" / "koi-bot.sh"
DRAW_POLICY_SCRIPT = REPO_ROOT / "tools" / "bot" / "koi_draw_policy.py"


class _FakeScore:
    def __init__(self, cp: int | None = None, *, mate: int | None = None) -> None:
        self._cp = cp
        self._mate = mate
        self.relative = self

    def is_mate(self) -> bool:
        return self._mate is not None

    def score(self, *, mate_score: int | None = None) -> int | None:
        if self._mate is not None:
            if mate_score is None:
                return None
            return mate_score if self._mate > 0 else -mate_score
        return self._cp


class _FakeWdl:
    def __init__(self, wins: int, draws: int, losses: int) -> None:
        self.wins = wins
        self.draws = draws
        self.losses = losses
        self.relative = self


class _FakePlayResult:
    def __init__(
        self,
        move: str | None,
        info: dict[str, object] | None = None,
        *,
        draw_offered: bool = False,
        resigned: bool = False,
    ) -> None:
        self.move = move
        self.ponder = None
        self.info = info or {}
        self.draw_offered = draw_offered
        self.resigned = resigned


class _FakeBoard:
    def __init__(
        self,
        *,
        pieces: int = 12,
        halfmove_clock: int = 0,
        plies: int = 20,
        pv_draw_kind: str | None = None,
        pv_draw_at_ply: int = 2,
    ) -> None:
        self.occupied = (1 << pieces) - 1
        self.halfmove_clock = halfmove_clock
        self.move_stack = [f"m{i}" for i in range(plies)]
        self._pv_draw_kind = pv_draw_kind
        self._pv_draw_at_ply = pv_draw_at_ply
        self._pushed = 0

    def copy(self, *, stack: bool = True) -> "_FakeBoard":  # noqa: ARG002
        clone = _FakeBoard(
            pieces=self.occupied.bit_count(),
            halfmove_clock=self.halfmove_clock,
            plies=len(self.move_stack),
            pv_draw_kind=self._pv_draw_kind,
            pv_draw_at_ply=self._pv_draw_at_ply,
        )
        clone._pushed = self._pushed
        return clone

    def is_legal(self, move: object) -> bool:
        return bool(move)

    def push(self, move: object) -> None:
        self._pushed += 1
        self.move_stack.append(str(move))

    def is_stalemate(self) -> bool:
        return self._pv_draw_kind == "stalemate" and self._pushed >= self._pv_draw_at_ply

    def is_insufficient_material(self) -> bool:
        return self._pv_draw_kind == "insufficient" and self._pushed >= self._pv_draw_at_ply

    def is_fifty_moves(self) -> bool:
        return self._pv_draw_kind == "fifty" and self._pushed >= self._pv_draw_at_ply

    def is_repetition(self, count: int = 3) -> bool:
        if self._pv_draw_kind == "threefold" and count <= 3:
            return self._pushed >= self._pv_draw_at_ply
        if self._pv_draw_kind == "twofold" and count <= 2:
            return self._pushed >= self._pv_draw_at_ply
        return False


class KoiBotScriptTests(unittest.TestCase):
    def test_script_uses_lf_line_endings_and_strict_mode(self) -> None:
        raw = BOT_SCRIPT.read_bytes()
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"), "koi-bot.sh must start with bash shebang and LF")
        self.assertNotIn(b"\r\n", raw, "koi-bot.sh must use LF line endings for macOS/Linux bash")
        text = raw.decode("utf-8")
        self.assertIn("set -euo pipefail", text)
        self.assertIn("umask 077", text)
        self.assertIn('chmod 600 "$CONFIG"', text)

    def test_matchmaking_defaults_and_config_template_contract(self) -> None:
        text = BOT_SCRIPT.read_text(encoding="utf-8")
        expected_snippets = (
            'MATCHMAKING="${KOI_BOT_MATCHMAKING:-true}"',
            'MATCHMAKING_TIMEOUT="${KOI_BOT_MATCHMAKING_TIMEOUT:-2}"',
            'MATCHMAKING_RATING_DIFF="${KOI_BOT_RATING_DIFF:-200}"',
            'MATCHMAKING_RATING_PREF="${KOI_BOT_RATING_PREFERENCE:-none}"',
            'OFFER_DRAW="${KOI_BOT_OFFER_DRAW:-true}"',
            'OFFER_DRAW_MOVES="${KOI_BOT_OFFER_DRAW_MOVES:-6}"',
            'OFFER_DRAW_PIECES="${KOI_BOT_OFFER_DRAW_PIECES:-10}"',
            'DRAW_RUNNER="$BOT_HOME/koi_draw_policy.py"',
            "  draw_or_resign:",
            "    offer_draw_enabled: $OFFER_DRAW",
            "    offer_draw_moves: $OFFER_DRAW_MOVES",
            "    offer_draw_pieces: $OFFER_DRAW_PIECES",
            "KOI_BOT_ENABLE_DRAW_HOOK=1",
            "max_increment: 180",
            "max_base: 10800",
            "bullet_requires_increment: false",
            "    - bullet",
            "    - blitz",
            "    - rapid",
            "    - classical",
            "allow_matchmaking: $MATCHMAKING",
            "challenge_timeout: $MATCHMAKING_TIMEOUT",
            "opponent_rating_difference: $MATCHMAKING_RATING_DIFF",
            'rating_preference: "$MATCHMAKING_RATING_PREF"',
            'challenge_filter: "fine"',
            "  overrides:",
            "    bullet:",
            "    rapid:",
            "    classical:",
            'REPO="nhatquang1701/Koi"',
        )
        for snippet in expected_snippets:
            self.assertIn(snippet, text, f"Missing expected koi-bot.sh snippet: {snippet}")
        self.assertNotIn("- correspondence", text)
        self.assertNotIn("challenge_days:", text)
        self.assertNotIn("Koi-engine", text)

    @unittest.skipUnless(os.name == "posix", "POSIX bash execution checks run on Linux and macOS")
    def test_posix_bash_syntax_help_unknown_command_and_reconfigure(self) -> None:
        syntax = subprocess.run(
            ["bash", "-n", str(BOT_SCRIPT)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        help_proc = subprocess.run(
            ["bash", str(BOT_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        self.assertIn("koi-bot.sh install", help_proc.stdout)
        self.assertIn("koi-bot.sh reconfigure", help_proc.stdout)

        bad_proc = subprocess.run(
            ["bash", str(BOT_SCRIPT), "not-a-real-subcommand"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("unknown command", bad_proc.stderr)

        with tempfile.TemporaryDirectory(prefix="koi-bot-test-") as tmp:
            bot_home = pathlib.Path(tmp)
            engines_dir = bot_home / "engines"
            engines_dir.mkdir(parents=True)
            (bot_home / "token").write_text("lip_testtoken1234567890\n", encoding="utf-8")
            (engines_dir / "koi.nnue").write_bytes(b"stub-nnue")
            mock_engine = engines_dir / "koi"
            mock_engine.write_text(
                "#!/usr/bin/env bash\n"
                "echo 'id name Koi 2.0.0'\n"
                "echo 'info string build deadbeef1234'\n"
                "echo 'option name Contempt type spin default 0 min 0 max 200'\n"
                "echo 'option name Dynamic Overhead type check default false'\n"
                "echo 'option name Move Overhead type spin default 50 min 0 max 5000'\n"
                "echo 'uciok'\n",
                encoding="utf-8",
            )
            mock_engine.chmod(0o755)

            env = os.environ.copy()
            env["KOI_BOT_HOME"] = str(bot_home)
            env.pop("KOI_BOT_RATING_DIFF", None)
            env.pop("KOI_BOT_MATCHMAKING_TIMEOUT", None)
            env.pop("KOI_BOT_RATING_PREFERENCE", None)
            env.pop("KOI_BOT_MATCHMAKING", None)

            reconf = subprocess.run(
                ["bash", str(BOT_SCRIPT), "reconfigure"],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(reconf.returncode, 0, reconf.stderr)

            config_path = bot_home / "config.yml"
            self.assertTrue(config_path.is_file())
            mode = stat.S_IMODE(config_path.stat().st_mode)
            self.assertEqual(mode, 0o600, f"config.yml must be chmod 600, got {oct(mode)}")

            cfg = config_path.read_text(encoding="utf-8")
            self.assertIn('token: "lip_testtoken1234567890"', cfg)
            self.assertIn("Contempt: 50", cfg)
            self.assertIn("Dynamic Overhead: true", cfg)
            self.assertIn("Move Overhead: 250", cfg)
            self.assertIn("offer_draw_enabled: true", cfg)
            self.assertIn("offer_draw_moves: 6", cfg)
            self.assertIn("offer_draw_pieces: 10", cfg)
            self.assertIn("resign_enabled: false", cfg)
            self.assertIn(f'EvalFile: "{engines_dir / "koi.nnue"}"', cfg)
            self.assertIn("commit deadbeef1234", cfg)
            self.assertIn("allow_matchmaking: true", cfg)
            self.assertIn("challenge_timeout: 2", cfg)
            self.assertIn("opponent_rating_difference: 200", cfg)
            self.assertIn('rating_preference: "none"', cfg)
            self.assertIn('challenge_filter: "fine"', cfg)
            self.assertIn("max_base: 10800", cfg)
            self.assertIn("max_increment: 180", cfg)
            self.assertIn("  overrides:", cfg)
            self.assertIn("    classical:", cfg)
            self.assertNotIn("- correspondence", cfg)
            self.assertNotIn("challenge_days:", cfg)

            # Verify env overrides apply cleanly.
            env["KOI_BOT_RATING_DIFF"] = "150"
            env["KOI_BOT_MATCHMAKING_TIMEOUT"] = "5"
            env["KOI_BOT_RATING_PREFERENCE"] = "higher"
            env["KOI_BOT_OFFER_DRAW"] = "false"
            env["KOI_BOT_OFFER_DRAW_MOVES"] = "8"
            env["KOI_BOT_OFFER_DRAW_PIECES"] = "8"
            reconf2 = subprocess.run(
                ["bash", str(BOT_SCRIPT), "reconfigure"],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(reconf2.returncode, 0, reconf2.stderr)
            cfg2 = config_path.read_text(encoding="utf-8")
            self.assertIn("opponent_rating_difference: 150", cfg2)
            self.assertIn("challenge_timeout: 5", cfg2)
            self.assertIn('rating_preference: "higher"', cfg2)
            self.assertIn("offer_draw_enabled: false", cfg2)
            self.assertIn("offer_draw_moves: 8", cfg2)
            self.assertIn("offer_draw_pieces: 8", cfg2)

            sprt_status = subprocess.run(
                ["bash", str(BOT_SCRIPT), "sprt-mode", "status"],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(sprt_status.returncode, 0, sprt_status.stderr)
            self.assertIn("OFF", sprt_status.stdout)


class KoiDrawPolicyTests(unittest.TestCase):
    def test_draw_policy_script_uses_lf_line_endings(self) -> None:
        raw = DRAW_POLICY_SCRIPT.read_bytes()
        self.assertTrue(raw.startswith(b"#!/usr/bin/env python3\n"))
        self.assertNotIn(b"\r\n", raw)

    def test_syzygy_draw_and_blessed_loss_offer_immediately_but_not_cursed_win(self) -> None:
        policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        board = _FakeBoard(pieces=5, halfmove_clock=0, plies=80)

        cursed_win = _FakePlayResult(
            "e3f2",
            {"score": _FakeScore(1), "wdl": _FakeWdl(0, 1000, 0), "tbhits": 1, "depth": 1},
        )
        self.assertFalse(policy.evaluate(cursed_win, board).offer_draw)

        no_tb = _FakePlayResult(
            "e3f2",
            {"score": _FakeScore(0), "wdl": _FakeWdl(0, 1000, 0), "tbhits": 0, "depth": 1},
        )
        self.assertFalse(policy.evaluate(no_tb, board).offer_draw)

        exact_draw = _FakePlayResult(
            "e3f2",
            {"score": _FakeScore(0), "wdl": _FakeWdl(0, 1000, 0), "tbhits": 1, "depth": 1},
        )
        decision = policy.evaluate(exact_draw, board)
        self.assertTrue(decision.offer_draw)
        self.assertEqual(decision.reason, "syzygy_draw")

        blessed_policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        blessed_loss = _FakePlayResult(
            "e3f2",
            {"score": _FakeScore(-1), "wdl": _FakeWdl(0, 1000, 0), "tbhits": 1, "depth": 1},
        )
        decision2 = blessed_policy.evaluate(blessed_loss, board)
        self.assertTrue(decision2.offer_draw)
        self.assertEqual(decision2.reason, "syzygy_draw")

    def test_forced_pv_draws_trigger_under_contempt_even_in_high_piece_middlegame(self) -> None:
        for draw_kind, expected_reason in (
            ("stalemate", "pv_stalemate"),
            ("insufficient", "pv_insufficient_material"),
            ("fifty", "pv_fifty_move_rule"),
            ("threefold", "pv_threefold_repetition"),
            ("twofold", "pv_repetition"),
        ):
            policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
            board = _FakeBoard(pieces=22, halfmove_clock=2, plies=34, pv_draw_kind=draw_kind, pv_draw_at_ply=2)
            res = _FakePlayResult(
                "e8e7",
                {"score": _FakeScore(-50), "depth": 10, "pv": ["e8e7", "g7g8", "e7e8", "g8g7"]},
            )
            decision = policy.evaluate(res, board)
            self.assertTrue(decision.offer_draw, f"Expected draw offer for {draw_kind}")
            self.assertEqual(decision.reason, expected_reason)

    def test_false_positive_guards_reject_non_draws_shallow_book_and_mate(self) -> None:
        policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        board = _FakeBoard(pieces=20, halfmove_clock=2, plies=30, pv_draw_kind="twofold", pv_draw_at_ply=2)

        # Winning/pressing (+50 cp), slight disadvantage (-49/-51 cp), shallow depth, mate, book move.
        for res in (
            _FakePlayResult("e8e7", {"score": _FakeScore(50), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(0), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(-49), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(-51), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(-50), "depth": 6, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(mate=3), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e2e4", {}),
            _FakePlayResult(None, {"score": _FakeScore(-50), "depth": 14}),
        ):
            self.assertFalse(policy.evaluate(res, board).offer_draw)

    def test_tt_truncated_repeated_search_draw_triggers_after_three_exact_contempt_moves(self) -> None:
        policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        for move_idx in range(3):
            board = _FakeBoard(pieces=18, halfmove_clock=6 + move_idx * 2, plies=40 + move_idx * 2)
            res = _FakePlayResult("e8e7", {"score": _FakeScore(-50), "depth": 12, "pv": ["e8e7"]})
            decision = policy.evaluate(res, board)
            if move_idx < 2:
                self.assertFalse(decision.offer_draw)
            else:
                self.assertTrue(decision.offer_draw)
                self.assertEqual(decision.reason, "repeated_search_draw")

    def test_dead_endgame_fortress_requires_low_pieces_stale_halfmove_and_streak(self) -> None:
        policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        # High halfmove but too many pieces -> does not trigger.
        for i in range(6):
            board = _FakeBoard(pieces=12, halfmove_clock=24 + i * 2, plies=70 + i * 2)
            res = _FakePlayResult("a1a2", {"score": _FakeScore(4), "depth": 14, "pv": ["a1a2"]})
            self.assertFalse(policy.evaluate(res, board).offer_draw)

        # <= 10 pieces, halfmove >= 20, depth >= 12, |cp| <= 10 for 6 moves -> triggers on 6th.
        for i in range(6):
            board = _FakeBoard(pieces=8, halfmove_clock=20 + i * 2, plies=90 + i * 2)
            res = _FakePlayResult("a1a2", {"score": _FakeScore(-6 if i % 2 else 7), "depth": 14, "pv": ["a1a2"]})
            decision = policy.evaluate(res, board)
            if i < 5:
                self.assertFalse(decision.offer_draw)
            else:
                self.assertTrue(decision.offer_draw)
                self.assertEqual(decision.reason, "dead_endgame_draw")

    def test_cooldown_prevents_spam_but_accepts_opponent_offer_and_first_syzygy_immediately(self) -> None:
        policy = koi_draw_policy.KoiDrawPolicy(
            koi_draw_policy.KoiDrawConfig(contempt_cp=50, offer_cooldown_moves=5)
        )
        board1 = _FakeBoard(pieces=14, halfmove_clock=4, plies=40, pv_draw_kind="twofold", pv_draw_at_ply=2)
        pv_draw = _FakePlayResult("e8e7", {"score": _FakeScore(-50), "depth": 10, "pv": ["e8e7", "g7g8"]})

        d1 = policy.evaluate(pv_draw, board1)
        self.assertTrue(d1.offer_draw)

        # Next move (2 plies later): suppressed by 5-move (10-ply) cooldown.
        board2 = _FakeBoard(pieces=14, halfmove_clock=6, plies=42, pv_draw_kind="twofold", pv_draw_at_ply=2)
        d2 = policy.evaluate(pv_draw, board2)
        self.assertFalse(d2.offer_draw)
        self.assertTrue(d2.reason.startswith("cooldown:"))

        # Opponent offers a draw on ply 44 -> accepted immediately despite cooldown.
        board3 = _FakeBoard(pieces=14, halfmove_clock=8, plies=44, pv_draw_kind="twofold", pv_draw_at_ply=2)
        d3 = policy.evaluate(pv_draw, board3, opponent_offered_draw=True)
        self.assertTrue(d3.offer_draw)

        # First proven Syzygy draw on ply 46 -> offered immediately despite cooldown.
        board4 = _FakeBoard(pieces=5, halfmove_clock=0, plies=46)
        tb_draw = _FakePlayResult(
            "e3f2",
            {"score": _FakeScore(0), "wdl": _FakeWdl(0, 1000, 0), "tbhits": 1, "depth": 1},
        )
        d4 = policy.evaluate(tb_draw, board4)
        self.assertTrue(d4.offer_draw)
        self.assertEqual(d4.reason, "syzygy_draw")

        # Subsequent Syzygy draw on ply 48 -> obeys cooldown unless opponent offers.
        board5 = _FakeBoard(pieces=5, halfmove_clock=2, plies=48)
        self.assertFalse(policy.evaluate(tb_draw, board5).offer_draw)

        # After 10 plies (ply 56) -> polite re-offer allowed.
        board6 = _FakeBoard(pieces=5, halfmove_clock=10, plies=56)
        self.assertTrue(policy.evaluate(tb_draw, board6).offer_draw)

    def test_disabled_policy_never_offers_draw(self) -> None:
        policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(enabled=False, contempt_cp=50))
        board = _FakeBoard(pieces=5, halfmove_clock=0, plies=80)
        tb_draw = _FakePlayResult(
            "e3f2",
            {"score": _FakeScore(0), "wdl": _FakeWdl(0, 1000, 0), "tbhits": 1, "depth": 1},
        )
        self.assertFalse(policy.evaluate(tb_draw, board, opponent_offered_draw=True).offer_draw)

    def test_install_lichess_bot_draw_hook_wraps_engine_wrapper_cleanly(self) -> None:
        class _FakeDrawCfg:
            offer_draw_enabled = True
            offer_draw_moves = 6
            offer_draw_pieces = 10

        class _MockEngineWrapper:
            def __init__(self) -> None:
                self.draw_or_resign = _FakeDrawCfg()
                self.configured: dict[str, object] = {}

            def configure(self, options: dict[str, object], game: object) -> None:  # noqa: ARG002
                self.configured = dict(options)

            def offer_draw_or_resign(self, result: _FakePlayResult, board: _FakeBoard) -> _FakePlayResult:  # noqa: ARG002
                # Simulate stock lichess-bot setting draw_offered=True on +0 cp
                # and setting resigned=True on -1200 cp.
                score = result.info.get("score")
                if isinstance(score, _FakeScore):
                    cp = score.score()
                    if cp is not None and cp <= -1000:
                        result.resigned = True
                    if cp is not None and abs(cp) == 0:
                        result.draw_offered = True
                return result

            def search(
                self,
                board: _FakeBoard,
                time_limit: object,  # noqa: ARG002
                ponder: bool,  # noqa: ARG002
                draw_offered: bool,  # noqa: ARG002
                root_moves: object,  # noqa: ARG002
            ) -> _FakePlayResult:
                return self.offer_draw_or_resign(self._next_result, board)

        fake_module = types.SimpleNamespace(EngineWrapper=_MockEngineWrapper)
        koi_draw_policy.install_lichess_bot_draw_hook(fake_module)
        # Idempotent second call must not double-wrap.
        koi_draw_policy.install_lichess_bot_draw_hook(fake_module)

        wrapper = _MockEngineWrapper()
        wrapper.configure({"Contempt": 50, "Threads": 4}, None)

        # Stock wrapper would falsely offer draw on +0 cp; KoiDrawPolicy suppresses it.
        wrapper._next_result = _FakePlayResult("e2e4", {"score": _FakeScore(0), "depth": 12, "pv": ["e2e4"]})
        res_equal = wrapper.search(_FakeBoard(pieces=28, halfmove_clock=0, plies=12), None, True, False, None)
        self.assertFalse(res_equal.draw_offered)

        # Forced PV draw at -50 cp (matching Contempt: 50) -> offers draw!
        wrapper._next_result = _FakePlayResult(
            "e8e7", {"score": _FakeScore(-50), "depth": 10, "pv": ["e8e7", "g7g8", "e7e8", "g8g7"]}
        )
        res_forced = wrapper.search(
            _FakeBoard(pieces=18, halfmove_clock=2, plies=40, pv_draw_kind="twofold", pv_draw_at_ply=2),
            None,
            True,
            False,
            None,
        )
        self.assertTrue(res_forced.draw_offered)
        self.assertFalse(res_forced.resigned)

        # Resignation behavior from stock offer_draw_or_resign is preserved.
        wrapper._next_result = _FakePlayResult("a1a2", {"score": _FakeScore(-1500), "depth": 12, "pv": ["a1a2"]})
        res_lost = wrapper.search(_FakeBoard(pieces=10, halfmove_clock=0, plies=42), None, True, False, None)
        self.assertTrue(res_lost.resigned)
        self.assertFalse(res_lost.draw_offered)

    def test_real_python_chess_pv_replay_when_available(self) -> None:
        try:
            import chess
            import chess.engine
        except ImportError:
            self.skipTest("python-chess not installed in this environment")

        # Real perpetual-check position verified against Koi 2.0.0 with Contempt=50.
        board = chess.Board("4Q2k/7p/6p1/8/8/8/rq5P/7K b - - 0 1")
        board.push_uci("h8g7")
        # Pad move_stack conceptually via a normal game prefix? Use min_pv_draw_ply=1 here.
        policy = koi_draw_policy.KoiDrawPolicy(
            koi_draw_policy.KoiDrawConfig(contempt_cp=50, min_pv_draw_ply=1)
        )
        pv_moves = [chess.Move.from_uci(u) for u in ("e8e7", "g7g8", "e7e8", "g8g7", "e8e7", "g7h6", "e7h4", "h6g7", "h4e7")]
        res = chess.engine.PlayResult(
            pv_moves[0],
            pv_moves[1],
            info={
                "depth": 10,
                "score": chess.engine.PovScore(chess.engine.Cp(-50), chess.WHITE),
                "pv": pv_moves,
            },
        )
        decision = policy.evaluate(res, board)
        self.assertTrue(decision.offer_draw)
        self.assertEqual(decision.reason, "pv_repetition")

        # Real Syzygy draw WDL (0, 1000, 0).
        tb_board = chess.Board("8/8/4k3/8/8/4K3/3R4/4r3 w - - 0 1")
        tb_res = chess.engine.PlayResult(
            chess.Move.from_uci("e3f2"),
            None,
            info={
                "depth": 1,
                "score": chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE),
                "wdl": chess.engine.PovWdl(chess.engine.Wdl(0, 1000, 0), chess.WHITE),
                "tbhits": 1,
                "pv": [chess.Move.from_uci("e3f2")],
            },
        )
        tb_policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        tb_decision = tb_policy.evaluate(tb_res, tb_board)
        self.assertTrue(tb_decision.offer_draw)
        self.assertEqual(tb_decision.reason, "syzygy_draw")


if __name__ == "__main__":
    unittest.main()
