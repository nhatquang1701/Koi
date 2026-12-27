"""Tests for tools/bot/koi-bot.sh contract, matchmaking config, and POSIX behavior."""

from __future__ import annotations

import datetime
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


class _FakeLegalMoves:
    def __init__(self, count: int) -> None:
        self._count = count

    def count(self) -> int:
        return self._count


class _FakeBoard:
    def __init__(
        self,
        *,
        pieces: int = 12,
        queens: int = 0,
        halfmove_clock: int = 0,
        plies: int = 20,
        pv_draw_kind: str | None = None,
        pv_draw_at_ply: int = 2,
        irreversible_moves: set[str] | None = None,
        opp_legal_count: int = 1,
        root_is_twofold: bool = False,
    ) -> None:
        self.occupied = (1 << pieces) - 1
        self.queens = queens
        self.halfmove_clock = halfmove_clock
        self.move_stack = [f"m{i}" for i in range(plies)]
        self._pv_draw_kind = pv_draw_kind
        self._pv_draw_at_ply = pv_draw_at_ply
        self._irreversible_moves = set(irreversible_moves or ())
        self._opp_legal_count = opp_legal_count
        self._root_is_twofold = root_is_twofold
        self._pushed = 0

    @property
    def legal_moves(self) -> _FakeLegalMoves:
        return _FakeLegalMoves(self._opp_legal_count if self._pushed == 1 else 20)

    def copy(self, *, stack: bool = True) -> "_FakeBoard":  # noqa: ARG002
        clone = _FakeBoard(
            pieces=self.occupied.bit_count(),
            queens=self.queens,
            halfmove_clock=self.halfmove_clock,
            plies=len(self.move_stack),
            pv_draw_kind=self._pv_draw_kind,
            pv_draw_at_ply=self._pv_draw_at_ply,
            irreversible_moves=self._irreversible_moves,
            opp_legal_count=self._opp_legal_count,
            root_is_twofold=self._root_is_twofold,
        )
        clone._pushed = self._pushed
        return clone

    def is_legal(self, move: object) -> bool:
        return bool(move)

    def is_irreversible(self, move: object) -> bool:
        return str(move) in self._irreversible_moves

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
        if self._pushed == 0 and self._root_is_twofold and count <= 2:
            return True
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
            'CONCURRENCY="${KOI_BOT_CONCURRENCY:-8}"',
            'HUMAN_RESERVED_SLOTS="${KOI_BOT_HUMAN_SLOTS:-4}"',
            'CHALLENGE_PREFERENCE="${KOI_BOT_CHALLENGE_PREFERENCE:-human}"',
            'THREADS="${KOI_BOT_THREADS:-1}"',
            'HASH_MB="${KOI_BOT_HASH:-128}"',
            'SOLO_THREADS="${KOI_BOT_SOLO_THREADS:-4}"',
            'SOLO_HASH_MB="${KOI_BOT_SOLO_HASH:-512}"',
            'TWO_GAME_THREADS="${KOI_BOT_CONCURRENT_THREADS:-2}"',
            'TWO_GAME_HASH_MB="${KOI_BOT_CONCURRENT_HASH:-256}"',
            'QUAD_THREADS="${KOI_BOT_QUAD_THREADS:-$THREADS}"',
            'QUAD_HASH_MB="${KOI_BOT_QUAD_HASH:-$HASH_MB}"',
            'HUMAN_LIGHT_MODE="${KOI_BOT_HUMAN_LIGHT_MODE:-true}"',
            'HUMAN_THREADS="${KOI_BOT_HUMAN_THREADS:-1}"',
            'HUMAN_HASH_MB="${KOI_BOT_HUMAN_HASH:-64}"',
            'HUMAN_PONDER="${KOI_BOT_HUMAN_PONDER:-false}"',
            'HUMAN_NICE="${KOI_BOT_HUMAN_NICE:-10}"',
            'DYNAMIC_RESOURCES="${KOI_BOT_DYNAMIC_RESOURCES:-true}"',
            'ACTIVE_ENGINES_DIR="$BOT_HOME/.active-engines"',
            'MATCHMAKING="${KOI_BOT_MATCHMAKING:-true}"',
            'ALLOW_DURING_GAMES="${KOI_BOT_ALLOW_DURING_GAMES:-true}"',
            'MATCHMAKING_TIMEOUT="${KOI_BOT_MATCHMAKING_TIMEOUT:-1}"',
            'DURING_GAME_WAIT_S="${KOI_BOT_DURING_GAME_WAIT_S:-60}"',
            'MATCHMAKING_MIN_RATING="${KOI_BOT_MIN_RATING:-0}"',
            'MATCHMAKING_MAX_RATING="${KOI_BOT_MAX_RATING:-4000}"',
            'MATCHMAKING_RATING_DIFF="${KOI_BOT_RATING_DIFF:-null}"',
            'MATCHMAKING_RATING_PREF="${KOI_BOT_RATING_PREFERENCE:-none}"',
            'OFFER_DRAW="${KOI_BOT_OFFER_DRAW:-true}"',
            'OFFER_DRAW_MOVES="${KOI_BOT_OFFER_DRAW_MOVES:-8}"',
            'OFFER_DRAW_PIECES="${KOI_BOT_OFFER_DRAW_PIECES:-8}"',
            'DRAW_RUNNER="$BOT_HOME/koi_draw_policy.py"',
            "  draw_or_resign:",
            "    offer_draw_enabled: $OFFER_DRAW",
            "    offer_draw_moves: $OFFER_DRAW_MOVES",
            "    offer_draw_pieces: $OFFER_DRAW_PIECES",
            "KOI_BOT_ENABLE_DRAW_HOOK=1",
            "KOI_BOT_HUMAN_LIGHT_MODE=",
            "KOI_BOT_HUMAN_THREADS=",
            "KOI_BOT_HUMAN_HASH=",
            "KOI_BOT_HUMAN_PONDER=",
            "KOI_BOT_HUMAN_NICE=",
            "  concurrency: $CONCURRENCY",
            "  games_reserved_for_humans: $reserved_humans",
            '  preference: "$CHALLENGE_PREFERENCE"',
            "  min_rating: 0",
            "  max_rating: 4000",
            "  rating_difference: null",
            "max_increment: 180",
            "max_base: 10800",
            "bullet_requires_increment: false",
            "    - bullet",
            "    - blitz",
            "    - rapid",
            "    - classical",
            "allow_matchmaking: $MATCHMAKING",
            "allow_during_games: $ALLOW_DURING_GAMES",
            "challenge_timeout: $MATCHMAKING_TIMEOUT",
            "opponent_min_rating: $MATCHMAKING_MIN_RATING",
            "opponent_max_rating: $MATCHMAKING_MAX_RATING",
            "opponent_rating_difference: $rating_diff_yaml",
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
            for key in (
                "KOI_BOT_CONCURRENCY",
                "KOI_BOT_HUMAN_SLOTS",
                "KOI_BOT_CHALLENGE_PREFERENCE",
                "KOI_BOT_THREADS",
                "KOI_BOT_HASH",
                "KOI_BOT_ALLOW_DURING_GAMES",
                "KOI_BOT_MIN_RATING",
                "KOI_BOT_MAX_RATING",
                "KOI_BOT_RATING_DIFF",
                "KOI_BOT_MATCHMAKING_TIMEOUT",
                "KOI_BOT_RATING_PREFERENCE",
                "KOI_BOT_MATCHMAKING",
            ):
                env.pop(key, None)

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
            self.assertIn("concurrency: 8", cfg)
            self.assertIn("games_reserved_for_humans: 4", cfg)
            self.assertIn('preference: "human"', cfg)
            self.assertIn("Threads: 1", cfg)
            self.assertIn("Hash: 128", cfg)
            self.assertIn("Contempt: 50", cfg)
            self.assertIn("Dynamic Overhead: true", cfg)
            self.assertIn("Move Overhead: 250", cfg)
            self.assertIn("offer_draw_enabled: true", cfg)
            self.assertIn("offer_draw_moves: 8", cfg)
            self.assertIn("offer_draw_pieces: 8", cfg)
            self.assertIn("resign_enabled: false", cfg)
            self.assertIn(f'EvalFile: "{engines_dir / "koi.nnue"}"', cfg)
            self.assertIn("commit deadbeef1234", cfg)
            self.assertIn("allow_matchmaking: true", cfg)
            self.assertIn("allow_during_games: true", cfg)
            self.assertIn("challenge_timeout: 1", cfg)
            self.assertIn("min_rating: 0", cfg)
            self.assertIn("max_rating: 4000", cfg)
            self.assertIn("rating_difference: null", cfg)
            self.assertIn("opponent_min_rating: 0", cfg)
            self.assertIn("opponent_max_rating: 4000", cfg)
            self.assertIn("opponent_rating_difference: null", cfg)
            self.assertIn('rating_preference: "none"', cfg)
            self.assertIn('challenge_filter: "fine"', cfg)
            self.assertIn("max_base: 10800", cfg)
            self.assertIn("max_increment: 180", cfg)
            self.assertIn("  overrides:", cfg)
            self.assertIn("    classical:", cfg)
            self.assertNotIn("- correspondence", cfg)
            self.assertNotIn("challenge_days:", cfg)

            # Verify env overrides apply cleanly.
            env["KOI_BOT_CONCURRENCY"] = "1"
            env["KOI_BOT_THREADS"] = "4"
            env["KOI_BOT_HASH"] = "512"
            env["KOI_BOT_ALLOW_DURING_GAMES"] = "false"
            env["KOI_BOT_MIN_RATING"] = "1200"
            env["KOI_BOT_MAX_RATING"] = "2800"
            env["KOI_BOT_RATING_DIFF"] = "150"
            env["KOI_BOT_MATCHMAKING_TIMEOUT"] = "5"
            env["KOI_BOT_RATING_PREFERENCE"] = "higher"
            env["KOI_BOT_OFFER_DRAW"] = "false"
            env["KOI_BOT_OFFER_DRAW_MOVES"] = "10"
            env["KOI_BOT_OFFER_DRAW_PIECES"] = "6"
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
            self.assertIn("concurrency: 1", cfg2)
            self.assertIn("games_reserved_for_humans: 0", cfg2)
            self.assertIn("Threads: 4", cfg2)
            self.assertIn("Hash: 512", cfg2)
            self.assertIn("allow_during_games: false", cfg2)
            self.assertIn("opponent_min_rating: 1200", cfg2)
            self.assertIn("opponent_max_rating: 2800", cfg2)
            self.assertIn("opponent_rating_difference: 150", cfg2)
            self.assertIn("challenge_timeout: 5", cfg2)
            self.assertIn('rating_preference: "higher"', cfg2)
            self.assertIn("offer_draw_enabled: false", cfg2)
            self.assertIn("offer_draw_moves: 10", cfg2)
            self.assertIn("offer_draw_pieces: 6", cfg2)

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

    def test_imminent_forced_pv_draws_trigger_strictly_when_unavoidable(self) -> None:
        cases = (
            ("stalemate", "pv_stalemate", 2, 1, 2),
            ("insufficient", "pv_insufficient_material", 2, 1, 2),
            ("fifty", "pv_fifty_move_rule", 3, 20, 98),
            ("threefold", "pv_threefold_repetition", 3, 20, 6),
        )
        for draw_kind, expected_reason, at_ply, opp_legal, halfmove in cases:
            policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
            board = _FakeBoard(
                pieces=18,
                halfmove_clock=halfmove,
                plies=34,
                pv_draw_kind=draw_kind,
                pv_draw_at_ply=at_ply,
                opp_legal_count=opp_legal,
            )
            res = _FakePlayResult(
                "e8e7",
                {"score": _FakeScore(-50), "depth": 12, "pv": ["e8e7", "g7g8", "e7e8", "g8g7"]},
            )
            decision = policy.evaluate(res, board)
            self.assertTrue(decision.offer_draw, f"Expected draw offer for {draw_kind}")
            self.assertEqual(decision.reason, expected_reason)

    def test_speculative_middlegame_repetition_pv_like_pga6qmd_is_rejected(self) -> None:
        # Regression: game Pga6QMdp move 29 had pieces=19, halfmove=0, capture 29...cxb3,
        # and a 13-ply PV drifting into repetition after 31. axb3; White deviated on move 30.
        policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))

        # 1) Irreversible capture + deep repetition PV (halfmove=0) -> MUST NOT offer.
        board_capture = _FakeBoard(
            pieces=19,
            queens=2,
            halfmove_clock=0,
            plies=57,
            pv_draw_kind="threefold",
            pv_draw_at_ply=11,
            irreversible_moves={"c4b3", "a2b3"},
        )
        res_capture = _FakePlayResult(
            "c4b3",
            {
                "score": _FakeScore(-50),
                "depth": 23,
                "pv": ["c4b3", "f6e8", "g7g8", "a2b3", "c6d4", "e8f6", "g8g7", "f6e8", "g7g8", "e8f6", "g8g7"],
            },
        )
        self.assertFalse(policy.evaluate(res_capture, board_capture).offer_draw)

        # 2) Speculative 2-fold repetition only (no 3-fold yet) -> MUST NOT offer.
        board_twofold = _FakeBoard(
            pieces=16, halfmove_clock=6, plies=40, pv_draw_kind="twofold", pv_draw_at_ply=2
        )
        res_twofold = _FakePlayResult(
            "e8e7", {"score": _FakeScore(-50), "depth": 14, "pv": ["e8e7", "g7g8", "e7e8", "g8g7"]}
        )
        self.assertFalse(policy.evaluate(res_twofold, board_twofold).offer_draw)

        # 3) 3-fold repetition 6 plies away (> 4 plies) -> MUST NOT offer yet.
        board_far = _FakeBoard(
            pieces=14, halfmove_clock=8, plies=40, pv_draw_kind="threefold", pv_draw_at_ply=6
        )
        res_far = _FakePlayResult(
            "e8e7",
            {"score": _FakeScore(-50), "depth": 14, "pv": ["e8e7", "g7g8", "e7e8", "g8g7", "e8e7", "g7g8"]},
        )
        self.assertFalse(policy.evaluate(res_far, board_far).offer_draw)

        # 4) Ply-2 stalemate/insufficient material when opponent has OTHER legal moves -> MUST NOT offer.
        board_nonforced = _FakeBoard(
            pieces=6, halfmove_clock=0, plies=60, pv_draw_kind="insufficient", pv_draw_at_ply=2, opp_legal_count=5
        )
        res_nonforced = _FakePlayResult(
            "e2e1", {"score": _FakeScore(-50), "depth": 14, "pv": ["e2e1", "f1e1"]}
        )
        self.assertFalse(policy.evaluate(res_nonforced, board_nonforced).offer_draw)

    def test_false_positive_guards_reject_non_draws_shallow_book_and_mate(self) -> None:
        policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        board = _FakeBoard(
            pieces=20, halfmove_clock=8, plies=30, pv_draw_kind="threefold", pv_draw_at_ply=2
        )

        # Winning/pressing (+50 cp), slight disadvantage (-49/-51 cp), shallow depth, mate, book move.
        for res in (
            _FakePlayResult("e8e7", {"score": _FakeScore(50), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(0), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(-49), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(-51), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(-50), "depth": 8, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e8e7", {"score": _FakeScore(mate=3), "depth": 14, "pv": ["e8e7", "g7g8"]}),
            _FakePlayResult("e2e4", {}),
            _FakePlayResult(None, {"score": _FakeScore(-50), "depth": 14}),
        ):
            self.assertFalse(policy.evaluate(res, board).offer_draw)

    def test_tt_truncated_repeated_search_draw_requires_four_reversible_moves_and_repetition_or_endgame(self) -> None:
        # Middlegame with NO repetition observed -> MUST NOT trigger even after 4 moves at -50.
        no_rep_policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        for move_idx in range(4):
            board = _FakeBoard(pieces=18, halfmove_clock=8 + move_idx * 2, plies=40 + move_idx * 2)
            res = _FakePlayResult("e8e7", {"score": _FakeScore(-50), "depth": 14, "pv": ["e8e7"]})
            self.assertFalse(no_rep_policy.evaluate(res, board).offer_draw)

        # Middlegame where an in-game repetition WAS observed during the 4-move streak -> triggers on 4th.
        rep_policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        for move_idx in range(4):
            board = _FakeBoard(
                pieces=18,
                halfmove_clock=8 + move_idx * 2,
                plies=40 + move_idx * 2,
                root_is_twofold=(move_idx == 2),
            )
            res = _FakePlayResult("e8e7", {"score": _FakeScore(-50), "depth": 14, "pv": ["e8e7"]})
            decision = rep_policy.evaluate(res, board)
            if move_idx < 3:
                self.assertFalse(decision.offer_draw)
            else:
                self.assertTrue(decision.offer_draw)
                self.assertEqual(decision.reason, "repeated_search_draw")

    def test_dead_endgame_fortress_requires_queenless_low_pieces_stale_halfmove_and_streak(self) -> None:
        policy = koi_draw_policy.KoiDrawPolicy(koi_draw_policy.KoiDrawConfig(contempt_cp=50))
        # Queen endgame (<= 8 pieces, high halfmove) -> MUST NOT trigger fortress heuristic.
        for i in range(8):
            board = _FakeBoard(pieces=6, queens=2, halfmove_clock=30 + i * 2, plies=70 + i * 2)
            res = _FakePlayResult("a1a2", {"score": _FakeScore(2), "depth": 16, "pv": ["a1a2"]})
            self.assertFalse(policy.evaluate(res, board).offer_draw)

        # Queenless <= 8 pieces, halfmove >= 30, depth >= 14, |cp| <= 5 for 8 reversible moves -> triggers on 8th.
        for i in range(8):
            board = _FakeBoard(pieces=8, queens=0, halfmove_clock=30 + i * 2, plies=90 + i * 2)
            res = _FakePlayResult("a1a2", {"score": _FakeScore(-4 if i % 2 else 5), "depth": 16, "pv": ["a1a2"]})
            decision = policy.evaluate(res, board)
            if i < 7:
                self.assertFalse(decision.offer_draw)
            else:
                self.assertTrue(decision.offer_draw)
                self.assertEqual(decision.reason, "dead_endgame_draw")

    def test_cooldown_prevents_spam_but_accepts_opponent_offer_and_first_syzygy_immediately(self) -> None:
        policy = koi_draw_policy.KoiDrawPolicy(
            koi_draw_policy.KoiDrawConfig(contempt_cp=50, offer_cooldown_moves=5)
        )
        board1 = _FakeBoard(
            pieces=14, halfmove_clock=6, plies=40, pv_draw_kind="threefold", pv_draw_at_ply=2
        )
        pv_draw = _FakePlayResult("e8e7", {"score": _FakeScore(-50), "depth": 12, "pv": ["e8e7", "g7g8"]})

        d1 = policy.evaluate(pv_draw, board1)
        self.assertTrue(d1.offer_draw)

        # Next move (2 plies later): suppressed by 5-move (10-ply) cooldown.
        board2 = _FakeBoard(
            pieces=14, halfmove_clock=8, plies=42, pv_draw_kind="threefold", pv_draw_at_ply=2
        )
        d2 = policy.evaluate(pv_draw, board2)
        self.assertFalse(d2.offer_draw)
        self.assertTrue(d2.reason.startswith("cooldown:"))

        # Opponent offers a draw on ply 44 -> accepted immediately despite cooldown.
        board3 = _FakeBoard(
            pieces=14, halfmove_clock=10, plies=44, pv_draw_kind="threefold", pv_draw_at_ply=2
        )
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
            offer_draw_moves = 8
            offer_draw_pieces = 8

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

        # Imminent forced threefold draw at -50 cp (matching Contempt: 50) -> offers draw!
        wrapper._next_result = _FakePlayResult(
            "e8e7", {"score": _FakeScore(-50), "depth": 12, "pv": ["e8e7", "g7g8", "e7e8", "g8g7"]}
        )
        res_forced = wrapper.search(
            _FakeBoard(pieces=18, halfmove_clock=6, plies=40, pv_draw_kind="threefold", pv_draw_at_ply=2),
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

        # 1) First pass of perpetual (no repetition yet in real game) -> must NOT jump the gun!
        board_first = chess.Board("4Q2k/7p/6p1/8/8/8/rq5P/7K b - - 0 1")
        board_first.push_uci("h8g7")
        policy = koi_draw_policy.KoiDrawPolicy(
            koi_draw_policy.KoiDrawConfig(contempt_cp=50, min_pv_draw_ply=1)
        )
        pv_first = [chess.Move.from_uci(u) for u in ("e8e7", "g7g8", "e7e8", "g8g7", "e8e7", "g7h6", "e7h4", "h6g7", "h4e7")]
        res_first = chess.engine.PlayResult(
            pv_first[0],
            pv_first[1],
            info={
                "depth": 12,
                "score": chess.engine.PovScore(chess.engine.Cp(-50), chess.WHITE),
                "pv": pv_first,
            },
        )
        self.assertFalse(policy.evaluate(res_first, board_first).offer_draw)

        # 2) Once the cycle has already occurred twice in-game, imminent 3-fold within <= 4 plies DOES offer!
        board_rep = chess.Board("6k1/7p/6p1/8/8/8/1r1q3P/4Q2K w - - 0 1")
        for u in ("e1e6", "g8g7", "e6e7", "g7g8", "e7e8", "g8g7", "e8e7", "g7g8", "e7e8", "g8g7"):
            board_rep.push_uci(u)
        pv_rep = [chess.Move.from_uci(u) for u in ("e8e7", "g7g8", "e7e8")]
        res_rep = chess.engine.PlayResult(
            pv_rep[0],
            pv_rep[1],
            info={
                "depth": 12,
                "score": chess.engine.PovScore(chess.engine.Cp(-50), chess.WHITE),
                "pv": pv_rep,
            },
        )
        decision = policy.evaluate(res_rep, board_rep)
        self.assertTrue(decision.offer_draw)
        self.assertEqual(decision.reason, "pv_threefold_repetition")

        # 3) Real Syzygy draw WDL (0, 1000, 0).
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


class KoiDynamicResourceScalingTests(unittest.TestCase):
    def test_active_engine_registry_tracks_live_pids_and_prunes_dead_markers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koi-reg-test-") as tmp:
            alive_pids = {1001, 1002}
            reg = koi_draw_policy.ActiveEngineRegistry(tmp, pid_alive_fn=lambda pid: pid in alive_pids)
            reg.register(1001)
            self.assertEqual(reg.active_count(), 1)
            reg.register(1002)
            self.assertEqual(reg.active_count(), 2)

            # Simulate PID 1002 crashing without unregister -> auto-pruned on next count.
            alive_pids.remove(1002)
            self.assertEqual(reg.active_count(), 1)
            self.assertFalse((pathlib.Path(tmp) / "1002").exists())

            reg.unregister(1001)
            self.assertEqual(reg.active_count(), 1)  # always clamped >= 1

    def test_resource_scaler_ladder_steady_state_and_low_clock_guards(self) -> None:
        scaler = koi_draw_policy.KoiResourceScaler(
            koi_draw_policy.KoiResourceConfig(
                enabled=True,
                solo_threads=4,
                solo_hash_mb=512,
                concurrent_threads=2,
                concurrent_hash_mb=256,
                quad_threads=1,
                quad_hash_mb=128,
                min_scale_down_hash_clock_s=5.0,
                min_scale_up_hash_clock_s=10.0,
            )
        )
        self.assertEqual(scaler.initial_options(1), {"Threads": 4, "Hash": 512})
        self.assertEqual(scaler.initial_options(2), {"Threads": 2, "Hash": 256})
        self.assertEqual(scaler.initial_options(3), {"Threads": 1, "Hash": 128})
        self.assertEqual(scaler.initial_options(4), {"Threads": 1, "Hash": 128})
        self.assertEqual(scaler.initial_options(5), {"Threads": 1, "Hash": 102})

        # Steady state across 1, 2, 3, 4 games (including 3 <-> 4 churn!) emits
        # zero setoption commands so python-chess preserves ponderhit and TT.
        for active, cur_t, cur_h in ((1, 4, 512), (2, 2, 256), (3, 1, 128), (4, 1, 128)):
            self.assertEqual(
                scaler.rebalance_changes(
                    active_engines=active,
                    current_threads=cur_t,
                    current_hash_mb=cur_h,
                    remaining_clock_s=60.0,
                ),
                {},
            )

        # Normal clock scale down 1 -> 2 and 2 -> 3 switches both Threads and Hash.
        self.assertEqual(
            scaler.rebalance_changes(
                active_engines=2, current_threads=4, current_hash_mb=512, remaining_clock_s=30.0
            ),
            {"Threads": 2, "Hash": 256},
        )
        self.assertEqual(
            scaler.rebalance_changes(
                active_engines=3, current_threads=2, current_hash_mb=256, remaining_clock_s=30.0
            ),
            {"Threads": 1, "Hash": 128},
        )
        # Low-clock (<5s) scale down drops Threads immediately without wiping TT.
        self.assertEqual(
            scaler.rebalance_changes(
                active_engines=2, current_threads=4, current_hash_mb=512, remaining_clock_s=3.0
            ),
            {"Threads": 2},
        )
        self.assertEqual(
            scaler.rebalance_changes(
                active_engines=3, current_threads=2, current_hash_mb=256, remaining_clock_s=3.0
            ),
            {"Threads": 1},
        )

        # Normal clock scale up 3 -> 2 and 2 -> 1 upgrades both Threads and Hash.
        self.assertEqual(
            scaler.rebalance_changes(
                active_engines=2, current_threads=1, current_hash_mb=128, remaining_clock_s=45.0
            ),
            {"Threads": 2, "Hash": 256},
        )
        self.assertEqual(
            scaler.rebalance_changes(
                active_engines=1, current_threads=2, current_hash_mb=256, remaining_clock_s=45.0
            ),
            {"Threads": 4, "Hash": 512},
        )
        # Low-clock (<10s) scale up upgrades Threads immediately without wiping TT.
        self.assertEqual(
            scaler.rebalance_changes(
                active_engines=2, current_threads=1, current_hash_mb=128, remaining_clock_s=6.0
            ),
            {"Threads": 2},
        )
        self.assertEqual(
            scaler.rebalance_changes(
                active_engines=1, current_threads=2, current_hash_mb=256, remaining_clock_s=6.0
            ),
            {"Threads": 4},
        )

    def test_build_resource_config_from_env_reads_all_tiers(self) -> None:
        keys = (
            "KOI_BOT_DYNAMIC_RESOURCES",
            "KOI_BOT_SOLO_THREADS",
            "KOI_BOT_SOLO_HASH",
            "KOI_BOT_CONCURRENT_THREADS",
            "KOI_BOT_CONCURRENT_HASH",
            "KOI_BOT_QUAD_THREADS",
            "KOI_BOT_QUAD_HASH",
        )
        saved = {k: os.environ.get(k) for k in keys}
        try:
            os.environ["KOI_BOT_DYNAMIC_RESOURCES"] = "true"
            os.environ["KOI_BOT_SOLO_THREADS"] = "4"
            os.environ["KOI_BOT_SOLO_HASH"] = "512"
            os.environ["KOI_BOT_CONCURRENT_THREADS"] = "2"
            os.environ["KOI_BOT_CONCURRENT_HASH"] = "256"
            os.environ["KOI_BOT_QUAD_THREADS"] = "1"
            os.environ["KOI_BOT_QUAD_HASH"] = "128"
            cfg = koi_draw_policy.build_resource_config_from_env()
            self.assertTrue(cfg.enabled)
            self.assertEqual((cfg.solo_threads, cfg.solo_hash_mb), (4, 512))
            self.assertEqual((cfg.concurrent_threads, cfg.concurrent_hash_mb), (2, 256))
            self.assertEqual((cfg.quad_threads, cfg.quad_hash_mb), (1, 128))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_engine_wrapper_hook_scales_across_four_concurrent_games_and_back(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koi-hook-res-") as tmp:
            alive_pids = {5001, 5002, 5003, 5004}
            reg = koi_draw_policy.ActiveEngineRegistry(tmp, pid_alive_fn=lambda pid: pid in alive_pids)

            class _FakeDrawCfg:
                offer_draw_enabled = False
                offer_draw_moves = 8
                offer_draw_pieces = 8

            class _FakeSimpleEngine:
                def __init__(self) -> None:
                    self.reconfigs: list[dict[str, object]] = []

                def configure(self, opts: dict[str, object]) -> None:
                    self.reconfigs.append(dict(opts))

            class _MockWrapper:
                def __init__(self, pid: int) -> None:
                    self._pid = pid
                    self.draw_or_resign = _FakeDrawCfg()
                    self.engine = _FakeSimpleEngine()
                    self.initial_opts: dict[str, object] = {}

                def get_pid(self) -> str:
                    return str(self._pid)

                def configure(self, options: dict[str, object], game: object) -> None:  # noqa: ARG002
                    self.initial_opts = dict(options)

                def offer_draw_or_resign(self, result: _FakePlayResult, board: _FakeBoard) -> _FakePlayResult:  # noqa: ARG002
                    return result

                def search(
                    self,
                    board: _FakeBoard,
                    time_limit: object,  # noqa: ARG002
                    ponder: bool,  # noqa: ARG002
                    draw_offered: bool,  # noqa: ARG002
                    root_moves: object,  # noqa: ARG002
                ) -> _FakePlayResult:
                    return self.offer_draw_or_resign(
                        _FakePlayResult("e2e4", {"score": _FakeScore(20), "depth": 12}), board
                    )

                def quit(self) -> None:
                    return None

            fake_module = types.SimpleNamespace(EngineWrapper=_MockWrapper)
            koi_draw_policy.install_lichess_bot_draw_hook(
                fake_module,
                resource_config=koi_draw_policy.KoiResourceConfig(
                    enabled=True,
                    solo_threads=4,
                    solo_hash_mb=512,
                    concurrent_threads=2,
                    concurrent_hash_mb=256,
                    quad_threads=1,
                    quad_hash_mb=128,
                ),
                registry=reg,
            )

            base_opts = {"Threads": 1, "Hash": 128, "Contempt": 50}
            board = _FakeBoard(pieces=28, halfmove_clock=0, plies=12)
            board.turn = True  # type: ignore[attr-defined]
            limit = types.SimpleNamespace(white_clock=60.0, black_clock=60.0)

            # Startup config validation (game=None) does NOT register a PID or scale.
            probe = _MockWrapper(5001)
            probe.configure(base_opts, None)
            self.assertEqual(probe.initial_opts["Threads"], 1)
            self.assertEqual(probe.initial_opts["Hash"], 128)

            # Game 1 starts solo -> gets 4 threads / 512 MB.
            g1 = _MockWrapper(5001)
            g1.configure(base_opts, object())
            self.assertEqual(g1.initial_opts["Threads"], 4)
            self.assertEqual(g1.initial_opts["Hash"], 512)
            g1.search(board, limit, True, False, None)
            self.assertEqual(g1.engine.reconfigs, [])

            # Game 2 starts -> gets 2 threads / 256 MB; Game 1 scales down to 2 / 256.
            g2 = _MockWrapper(5002)
            g2.configure(base_opts, object())
            self.assertEqual(g2.initial_opts["Threads"], 2)
            self.assertEqual(g2.initial_opts["Hash"], 256)
            g1.search(board, limit, True, False, None)
            self.assertEqual(g1.engine.reconfigs, [{"Threads": 2, "Hash": 256}])

            # Game 3 starts -> gets 1 thread / 128 MB; Games 1 and 2 scale down to 1 / 128.
            g3 = _MockWrapper(5003)
            g3.configure(base_opts, object())
            self.assertEqual(g3.initial_opts["Threads"], 1)
            self.assertEqual(g3.initial_opts["Hash"], 128)
            g1.search(board, limit, True, False, None)
            g2.search(board, limit, True, False, None)
            self.assertEqual(
                g1.engine.reconfigs,
                [{"Threads": 2, "Hash": 256}, {"Threads": 1, "Hash": 128}],
            )
            self.assertEqual(g2.engine.reconfigs, [{"Threads": 1, "Hash": 128}])

            # Game 4 starts -> gets 1 thread / 128 MB; Games 1-3 stay steady (no TT wipe!).
            g4 = _MockWrapper(5004)
            g4.configure(base_opts, object())
            self.assertEqual(g4.initial_opts["Threads"], 1)
            self.assertEqual(g4.initial_opts["Hash"], 128)
            g1.search(board, limit, True, False, None)
            g2.search(board, limit, True, False, None)
            g3.search(board, limit, True, False, None)
            self.assertEqual(len(g1.engine.reconfigs), 2)
            self.assertEqual(len(g2.engine.reconfigs), 1)
            self.assertEqual(g3.engine.reconfigs, [])

            # Game 4 finishes (4 -> 3) -> still in 1T/128M tier, zero churn!
            g4.quit()
            g1.search(board, limit, True, False, None)
            self.assertEqual(len(g1.engine.reconfigs), 2)

            # Game 3 finishes (3 -> 2) -> Games 1 and 2 scale up to 2 threads / 256 MB.
            g3.quit()
            g1.search(board, limit, True, False, None)
            g2.search(board, limit, True, False, None)
            self.assertEqual(g1.engine.reconfigs[-1], {"Threads": 2, "Hash": 256})
            self.assertEqual(g2.engine.reconfigs[-1], {"Threads": 2, "Hash": 256})

            # Game 2 finishes (2 -> 1) -> Game 1 scales back up to 4 threads / 512 MB.
            g2.quit()
            g1.search(board, limit, True, False, None)
            self.assertEqual(
                g1.engine.reconfigs,
                [
                    {"Threads": 2, "Hash": 256},
                    {"Threads": 1, "Hash": 128},
                    {"Threads": 2, "Hash": 256},
                    {"Threads": 4, "Hash": 512},
                ],
            )
            g1.quit()


class KoiMatchmakingDuringGamesTests(unittest.TestCase):
    def test_matchmaking_hook_shortens_wait_excludes_active_opponents_and_shortens_later_decline(self) -> None:
        calls: list[tuple[int, int, int, bool, bool]] = []

        class _MockMatchmaking:
            def __init__(self, li: object, config: object, user_profile: object) -> None:  # noqa: ARG002
                self.matchmaking_cfg = config.matchmaking  # type: ignore[attr-defined]
                self.permablock = False
                self.challenge_type_acceptable: dict[tuple[str, str], datetime.timedelta] = {}
                self.max_wait_time = (
                    datetime.timedelta(minutes=10)
                    if self.matchmaking_cfg.allow_during_games
                    else datetime.timedelta(days=365000)
                )

            def in_block_list(self, username: str) -> bool:
                return (username, "") in self.challenge_type_acceptable

            def add_challenge_filter(
                self,
                username: str,
                game_aspect: str,
                timeout: datetime.timedelta,
                *,
                add_to_file: bool,  # noqa: ARG002
            ) -> None:
                self.challenge_type_acceptable[(username, game_aspect)] = timeout

            def declined_challenge(self, event: dict[str, object], active_games: dict[str, str]) -> None:  # noqa: ARG002
                ch = event["challenge"]  # type: ignore[index]
                dest = ch["destUser"]["name"]  # type: ignore[index]
                reason = ch["declineReasonKey"]  # type: ignore[index]
                aspect = "classical" if reason == "tooSlow" else ""
                self.add_challenge_filter(dest, aspect, datetime.timedelta(days=1), add_to_file=True)

            def challenge(
                self,
                active_games: dict[str, str],
                challenge_queue: list[object],
                max_bot_games: int,
            ) -> None:
                calls.append(
                    (
                        len(active_games),
                        len(challenge_queue),
                        max_bot_games,
                        self.in_block_list("BotA"),
                        self.in_block_list("OtherBot"),
                    )
                )

        fake_mod = types.SimpleNamespace(Matchmaking=_MockMatchmaking)
        koi_draw_policy.install_lichess_bot_matchmaking_hook(
            fake_mod, during_game_wait_s=60, later_cooldown_s=600
        )
        # Idempotent second install does not double-wrap.
        koi_draw_policy.install_lichess_bot_matchmaking_hook(
            fake_mod, during_game_wait_s=60, later_cooldown_s=600
        )

        cfg_on = types.SimpleNamespace(
            challenge=types.SimpleNamespace(concurrency=4),
            matchmaking=types.SimpleNamespace(allow_during_games=True),
        )
        mm_on = _MockMatchmaking(None, cfg_on, {})
        self.assertEqual(mm_on.max_wait_time, datetime.timedelta(seconds=60))

        # Active games < concurrency -> outgoing challenges proceed AND skip BotA (already playing).
        mm_on.challenge({"g1": "BOT BotA"}, [], 4)
        mm_on.challenge({"g1": "BotA", "g2": "HumanB", "g3": "BotC"}, [], 4)
        self.assertEqual(calls, [(1, 0, 4, True, False), (3, 0, 4, True, False)])
        # After challenge() exits, BotA is no longer temporarily blocked.
        self.assertFalse(mm_on.in_block_list("BotA"))

        # At full concurrency (4 active, or 3 active + 1 queued) -> blocked to protect cap.
        mm_on.challenge({"g1": "BotA", "g2": "HumanB", "g3": "HumanC", "g4": "HumanD"}, [], 4)
        mm_on.challenge({"g1": "BotA", "g2": "HumanB", "g3": "BotC"}, [object()], 4)
        self.assertEqual(len(calls), 2)

        # Temporary "later" busy decline is shortened from 24h to 10 min (600 s).
        mm_on.declined_challenge(
            {"challenge": {"destUser": {"name": "BusyBot"}, "declineReasonKey": "later"}},
            {},
        )
        self.assertEqual(
            mm_on.challenge_type_acceptable[("BusyBot", "")], datetime.timedelta(seconds=600)
        )

        # Policy decline ("tooSlow") keeps upstream's full 24h cooldown on that speed.
        mm_on.declined_challenge(
            {"challenge": {"destUser": {"name": "FastOnlyBot"}, "declineReasonKey": "tooSlow"}},
            {},
        )
        self.assertEqual(
            mm_on.challenge_type_acceptable[("FastOnlyBot", "classical")], datetime.timedelta(days=1)
        )

        # When allow_during_games is False, max_wait_time remains forever (untouched).
        cfg_off = types.SimpleNamespace(
            challenge=types.SimpleNamespace(concurrency=4),
            matchmaking=types.SimpleNamespace(allow_during_games=False),
        )
        mm_off = _MockMatchmaking(None, cfg_off, {})
        self.assertEqual(mm_off.max_wait_time, datetime.timedelta(days=365000))

        # Active bot tournament reserves one concurrency slot (4 -> 3) for tournament rounds.
        mm_on._koi_tournament_manager = types.SimpleNamespace(has_active_tournament=True)
        mm_on.challenge({"g1": "BotA", "g2": "HumanB", "g3": "BotC"}, [], 4)
        self.assertEqual(len(calls), 2)
        mm_on.challenge({"g1": "BotA", "g2": "HumanB"}, [], 4)
        self.assertEqual(len(calls), 3)


class KoiBotTournamentManagerTests(unittest.TestCase):
    def test_parse_tournament_identifier_and_clock_perf_classification(self) -> None:
        self.assertEqual(
            koi_draw_policy.parse_tournament_identifier("WXEoWldU"),
            ("arena", "WXEoWldU"),
        )
        self.assertEqual(
            koi_draw_policy.parse_tournament_identifier("https://lichess.org/tournament/WXEoWldU"),
            ("arena", "WXEoWldU"),
        )
        self.assertEqual(
            koi_draw_policy.parse_tournament_identifier("https://lichess.org/swiss/AbCdEf12"),
            ("swiss", "AbCdEf12"),
        )
        with self.assertRaises(ValueError):
            koi_draw_policy.parse_tournament_identifier("not valid id!!!")

        self.assertEqual(
            koi_draw_policy.classify_clock_perf({"limit": 30, "increment": 0}),
            "ultraBullet",
        )
        self.assertEqual(
            koi_draw_policy.classify_clock_perf({"limit": 15, "increment": 0}),
            "ultraBullet",
        )
        self.assertEqual(
            koi_draw_policy.classify_clock_perf({"limit": 60, "increment": 0}),
            "bullet",
        )
        self.assertEqual(
            koi_draw_policy.classify_clock_perf({"limit": 180, "increment": 2}),
            "blitz",
        )
        self.assertEqual(
            koi_draw_policy.classify_clock_perf({"limit": 360, "increment": 7}),
            "rapid",
        )
        self.assertEqual(
            koi_draw_policy.classify_clock_perf({"limit": 1800, "increment": 15}),
            "classical",
        )
        self.assertEqual(
            koi_draw_policy.classify_clock_perf({"limit": 30, "increment": 60}),
            "classical",
        )

    def test_missing_tournament_write_scope_joins_open_teams_but_skips_tournament_joins(self) -> None:
        import json

        calls: list[tuple[str, str, str]] = []

        def fake_request(
            method: str,
            url: str,
            *,
            headers: dict[str, str] | None = None,  # noqa: ARG001
            data: bytes | None = None,
            timeout: float = 15.0,  # noqa: ARG001
        ) -> tuple[int, str, dict[str, str]]:
            body_text = data.decode("utf-8") if data else ""
            calls.append((method, url, body_text))
            if url.endswith("/api/token/test"):
                return (200, json.dumps({"tok": {"scopes": "bot:play,team:read,team:write"}}), {})
            if url.endswith("/api/team/of/koi_engine"):
                return (200, json.dumps([]), {})
            if url.endswith("/api/team/daily-bot-tournaments"):
                return (200, json.dumps({"id": "daily-bot-tournaments", "open": True}), {})
            if url.endswith("/api/team/closed-team"):
                return (200, json.dumps({"id": "closed-team", "open": False}), {})
            if url.endswith("/team/daily-bot-tournaments/join"):
                return (200, json.dumps({"ok": True}), {})
            raise AssertionError(f"Unexpected request: {method} {url}")

        now = 1_700_000_000.0
        mgr = koi_draw_policy.KoiTournamentManager(
            base_url="https://lichess.org",
            token="tok",
            username="koi_engine",
            config=koi_draw_policy.KoiTournamentConfig(
                teams=("daily-bot-tournaments", "closed-team"),
                auto_join_teams=True,
            ),
            request_fn=fake_request,
            now_fn=lambda: now,
        )
        mgr.tick()
        self.assertFalse(mgr.has_tournament_write)
        self.assertTrue(mgr.has_team_write)
        self.assertEqual(mgr.joined_teams, {"daily-bot-tournaments"})
        self.assertFalse(any("/api/tournament/" in u for _, u, _ in calls))
        self.assertFalse(any("/team/closed-team/join" in u for _, u, _ in calls))

    def test_auto_joins_eligible_arenas_swiss_and_keeps_single_started_arena_paired(self) -> None:
        import json

        now_box = [1_700_000_000.0]
        arena_a_finished = [False]
        post_calls: list[tuple[str, str]] = []

        upcoming_ts = int((now_box[0] + 3600) * 1000)
        far_future_ts = int((now_box[0] + 10 * 86_400) * 1000)

        arena_details: dict[str, dict[str, object]] = {
            "startedA": {
                "id": "startedA",
                "fullName": "Daily BOT Blitz Arena",
                "variant": "standard",
                "perf": {"key": "blitz"},
                "clock": {"limit": 180, "increment": 2},
                "isStarted": True,
                "isFinished": False,
                "botsAllowed": True,
                "nbPlayers": 14,
                "secondsToFinish": 1800,
                "verdicts": {"accepted": True},
            },
            "startedB": {
                "id": "startedB",
                "fullName": "Overlapping BOT Team Battle",
                "variant": "standard",
                "perf": {"key": "rapid"},
                "clock": {"limit": 600, "increment": 0},
                "isStarted": True,
                "isFinished": False,
                "botsAllowed": True,
                "nbPlayers": 10,
                "secondsToFinish": 3600,
                "verdicts": {"accepted": True},
                "teamBattle": {"teams": {"daily-bot-tournaments": ["Daily Bot Tournaments", None]}},
            },
            "upcomingOK": {
                "id": "upcomingOK",
                "fullName": "Upcoming BOT Team Battle",
                "variant": "standard",
                "perf": {"key": "blitz"},
                "clock": {"limit": 180, "increment": 0},
                "startsAt": upcoming_ts,
                "isStarted": False,
                "isFinished": False,
                "botsAllowed": True,
                "verdicts": {"accepted": True},
                "teamBattle": {"teams": {"daily-bot-tournaments": ["Daily Bot Tournaments", None]}},
            },
            "noBots": {
                "id": "noBots",
                "fullName": "Humans Only Arena",
                "variant": "standard",
                "perf": {"key": "blitz"},
                "clock": {"limit": 180, "increment": 0},
                "startsAt": upcoming_ts,
                "isStarted": False,
                "isFinished": False,
                "botsAllowed": False,
                "verdicts": {"accepted": False},
            },
            "tooFar": {
                "id": "tooFar",
                "fullName": "Far Future BOT Arena",
                "variant": "standard",
                "perf": {"key": "blitz"},
                "clock": {"limit": 180, "increment": 0},
                "startsAt": far_future_ts,
                "isStarted": False,
                "isFinished": False,
                "botsAllowed": True,
                "verdicts": {"accepted": True},
            },
        }
        swiss_details: dict[str, dict[str, object]] = {
            "swissOK": {
                "id": "swissOK",
                "name": "Bot Swiss Standard",
                "status": "created",
                "variant": "standard",
                "clock": {"limit": 300, "increment": 3},
                "startsAt": upcoming_ts,
                "verdicts": {"accepted": True},
            },
            "swissNoBot": {
                "id": "swissNoBot",
                "name": "Human Swiss",
                "status": "created",
                "variant": "standard",
                "clock": {"limit": 300, "increment": 3},
                "startsAt": upcoming_ts,
                "verdicts": {"accepted": False},
            },
        }

        def fake_request(
            method: str,
            url: str,
            *,
            headers: dict[str, str] | None = None,  # noqa: ARG001
            data: bytes | None = None,
            timeout: float = 15.0,  # noqa: ARG001
        ) -> tuple[int, str, dict[str, str]]:
            body_text = data.decode("utf-8") if data else ""
            if method == "POST" and not url.endswith("/api/token/test"):
                post_calls.append((url, body_text))
                return (200, json.dumps({"ok": True}), {})
            if url.endswith("/api/token/test"):
                return (
                    200,
                    json.dumps({"tok": {"scopes": "bot:play,team:write,tournament:write"}}),
                    {},
                )
            if url.endswith("/api/team/of/koi_engine"):
                return (200, json.dumps([{"id": "daily-bot-tournaments"}]), {})
            if "/api/team/daily-bot-tournaments/arena" in url and "status=started" in url:
                rows = [
                    {
                        "id": "startedA",
                        "status": 20,
                        "variant": {"key": "standard"},
                        "perf": {"key": "blitz"},
                        "clock": {"limit": 180, "increment": 2},
                    },
                    {
                        "id": "startedB",
                        "status": 20,
                        "variant": {"key": "standard"},
                        "perf": {"key": "rapid"},
                        "clock": {"limit": 600, "increment": 0},
                    },
                    {
                        "id": "bad960",
                        "status": 20,
                        "variant": {"key": "chess960"},
                        "perf": {"key": "chess960"},
                        "clock": {"limit": 180, "increment": 0},
                    },
                    {
                        "id": "badUltra",
                        "status": 20,
                        "variant": {"key": "standard"},
                        "clock": {"limit": 30, "increment": 0},
                    },
                ]
                return (200, "\n".join(json.dumps(r) for r in rows), {})
            if "/api/team/daily-bot-tournaments/arena" in url and "status=created" in url:
                rows = [
                    {
                        "id": "upcomingOK",
                        "status": 10,
                        "variant": {"key": "standard"},
                        "perf": {"key": "blitz"},
                        "clock": {"limit": 180, "increment": 0},
                        "startsAt": upcoming_ts,
                    },
                    {
                        "id": "noBots",
                        "status": 10,
                        "variant": {"key": "standard"},
                        "perf": {"key": "blitz"},
                        "clock": {"limit": 180, "increment": 0},
                        "startsAt": upcoming_ts,
                    },
                    {
                        "id": "tooFar",
                        "status": 10,
                        "variant": {"key": "standard"},
                        "perf": {"key": "blitz"},
                        "clock": {"limit": 180, "increment": 0},
                        "startsAt": far_future_ts,
                    },
                ]
                return (200, "\n".join(json.dumps(r) for r in rows), {})
            if "/api/team/daily-bot-tournaments/swiss" in url and "status=started" in url:
                return (200, "", {})
            if "/api/team/daily-bot-tournaments/swiss" in url and "status=created" in url:
                rows = [
                    {
                        "id": "swissOK",
                        "status": "created",
                        "variant": "standard",
                        "clock": {"limit": 300, "increment": 3},
                        "startsAt": upcoming_ts,
                    },
                    {
                        "id": "swissNoBot",
                        "status": "created",
                        "variant": "standard",
                        "clock": {"limit": 300, "increment": 3},
                        "startsAt": upcoming_ts,
                    },
                ]
                return (200, "\n".join(json.dumps(r) for r in rows), {})
            if "/api/tournament/" in url:
                tid = url.rsplit("/", 1)[-1]
                d = dict(arena_details[tid])
                if tid == "startedA" and arena_a_finished[0]:
                    d["isFinished"] = True
                return (200, json.dumps(d), {})
            if "/api/swiss/" in url:
                sid = url.rsplit("/", 1)[-1]
                return (200, json.dumps(swiss_details[sid]), {})
            raise AssertionError(f"Unexpected request: {method} {url}")

        mgr = koi_draw_policy.KoiTournamentManager(
            base_url="https://lichess.org",
            token="tok",
            username="koi_engine",
            config=koi_draw_policy.KoiTournamentConfig(
                teams=("daily-bot-tournaments",),
                poll_interval_s=300,
                pair_keepalive_s=45,
            ),
            request_fn=fake_request,
            now_fn=lambda: now_box[0],
        )

        # Tick 1: joins upcomingOK (with team), pins startedA ONLY (pairMeAsap=true), joins swissOK.
        mgr.tick()
        self.assertEqual(mgr.active_arena_id, "startedA")
        self.assertTrue(mgr.has_active_tournament)
        self.assertIn(("https://lichess.org/api/tournament/upcomingOK/join", "team=daily-bot-tournaments"), post_calls)
        self.assertIn(("https://lichess.org/api/tournament/startedA/join", "pairMeAsap=true"), post_calls)
        self.assertIn(("https://lichess.org/api/swiss/swissOK/join", ""), post_calls)
        # Never joins startedB while startedA is pinned, nor chess960/ultra/noBots/tooFar/swissNoBot.
        joined_urls = [u for u, _ in post_calls]
        for forbidden in ("startedB", "bad960", "badUltra", "noBots", "tooFar", "swissNoBot"):
            self.assertFalse(any(forbidden in u for u in joined_urls), f"Should not join {forbidden}")

        # Tick 2 (+50s): refreshes pairMeAsap=true on startedA only (no full poll yet).
        post_calls.clear()
        now_box[0] += 50.0
        mgr.tick()
        self.assertEqual(
            post_calls,
            [("https://lichess.org/api/tournament/startedA/join", "pairMeAsap=true")],
        )

        # Tick 3 (+310s, startedA finished): unpins startedA and pins startedB with team + pairMeAsap!
        post_calls.clear()
        arena_a_finished[0] = True
        now_box[0] += 310.0
        mgr.tick()
        self.assertEqual(mgr.active_arena_id, "startedB")
        self.assertEqual(
            post_calls,
            [
                (
                    "https://lichess.org/api/tournament/startedB/join",
                    "team=daily-bot-tournaments&pairMeAsap=true",
                )
            ],
        )

    def test_bot_script_wires_tournament_env_and_subcommands(self) -> None:
        script = BOT_SCRIPT.read_text(encoding="utf-8")
        for token in (
            "KOI_BOT_TOURNAMENTS",
            "KOI_BOT_TOURNAMENT_TEAMS",
            "KOI_BOT_AUTO_JOIN_TEAMS",
            "KOI_BOT_TOURNAMENT_PAIR_S",
            "tournaments) run_koi_cli tournaments",
            "join-team) run_koi_cli join-team",
            "join-tournament) run_koi_cli join-tournament",
            "quota) run_koi_cli quota",
            "brain|schedule) run_koi_cli brain",
            "set-token) cmd_set_token",
            "KOI_BOT_QUOTA_PACING",
            "KOI_BOT_QUOTA_DAILY_LIMIT",
            "KOI_BOT_QUOTA_MODERATE_AT",
            "KOI_BOT_QUOTA_CONSERVE_AT",
            "KOI_BOT_QUOTA_CRITICAL_AT",
            "KOI_BOT_QUOTA_RESERVE_SLOTS",
            "KOI_BOT_QUOTA_SYNC_S",
            "KOI_BOT_TOURNAMENT_PREP_S",
            "KOI_BOT_TOURNAMENT_DRAIN_S",
            "KOI_BOT_TOURNAMENT_EXCLUSIVE_BOTS",
            "KOI_BOT_TOURNAMENT_THREADS",
            "KOI_BOT_TOURNAMENT_HASH",
            "KOI_BOT_TOURNAMENT_YIELD_THREADS",
            "KOI_BOT_TOURNAMENT_YIELD_HASH",
            "KOI_BOT_TOURNAMENT_YIELD_NICE",
            "KOI_BOT_TOURNAMENT_STATE_FILE",
            "KOI_BOT_DYNAMIC_CONTEMPT",
        ):
            self.assertIn(token, script)


class KoiBotQuotaPacingTests(unittest.TestCase):
    @staticmethod
    def _make_game_row(
        gid: str,
        created_at_s: float,
        *,
        speed: str = "blitz",
        source: str = "friend",
        white_title: str = "BOT",
        black_title: str = "BOT",
    ) -> dict[str, object]:
        return {
            "id": gid,
            "createdAt": int(created_at_s * 1000),
            "speed": speed,
            "source": source,
            "players": {
                "white": {"user": {"name": "koi_engine", "title": white_title}},
                "black": {"user": {"name": "other_bot", "title": black_title}},
            },
        }

    def test_tracker_sync_filters_tournaments_humans_expired_and_merges_live_games(self) -> None:
        import json

        now_box = [1_700_000_000.0]
        rows = [
            # Counts: 2 recent friend bot-vs-bot games (1 bullet, 1 classical).
            self._make_game_row("bvb1", now_box[0] - 80_000, speed="bullet", source="friend"),
            self._make_game_row("bvb2", now_box[0] - 3_600, speed="classical", source="friend"),
            # Ignored: Arena and Swiss bot-vs-bot games (exempt from bot.vsBot.day).
            self._make_game_row("arena1", now_box[0] - 1_200, speed="rapid", source="arena"),
            self._make_game_row("swiss1", now_box[0] - 1_200, speed="blitz", source="swiss"),
            # Ignored: Human vs bot games.
            self._make_game_row("human1", now_box[0] - 600, speed="bullet", source="friend", black_title=""),
            self._make_game_row("human2", now_box[0] - 600, speed="rapid", source="friend", white_title="GM"),
            # Ignored: Older than rolling 24h window.
            self._make_game_row("old1", now_box[0] - 90_000, speed="blitz", source="friend"),
        ]
        ndjson = "\n".join(json.dumps(r) for r in rows)
        seen_urls: list[str] = []

        def fake_request(
            method: str,  # noqa: ARG001
            url: str,
            *,
            headers: dict[str, str] | None = None,  # noqa: ARG001
            data: bytes | None = None,  # noqa: ARG001
            timeout: float = 15.0,  # noqa: ARG001
        ) -> tuple[int, str, dict[str, str]]:
            seen_urls.append(url)
            return (200, ndjson, {})

        tracker = koi_draw_policy.BotQuotaTracker(
            base_url="https://lichess.org",
            token="tok",
            username="koi_engine",
            config=koi_draw_policy.BotQuotaConfig(
                daily_limit=100,
                moderate_at=50,
                conserve_at=70,
                critical_at=85,
                sync_interval_s=300,
            ),
            request_fn=fake_request,
            now_fn=lambda: now_box[0],
        )

        # Record a brand-new live game before sync -> preserved across sync for 180s.
        tracker.record_bot_game("live99", speed="rapid")
        self.assertTrue(tracker.sync_from_lichess(force=True))
        self.assertIn("ongoing=true", seen_urls[0])
        st = tracker.status()
        self.assertEqual(st.used, 3)
        self.assertEqual(st.tier, "normal")
        self.assertEqual(st.allowed_bot_speeds, ("bullet", "blitz", "rapid", "classical"))
        self.assertEqual(st.speed_breakdown, {"bullet": 1, "classical": 1, "rapid": 1})
        self.assertAlmostEqual(st.next_expiry_in_s or 0.0, 6_400.0, places=1)

        # Throttled sync within sync_interval_s does not fire a second HTTP request.
        self.assertFalse(tracker.sync_from_lichess())
        self.assertEqual(len(seen_urls), 1)

        # Advance past bvb1 expiry (>86400s from its createdAt) -> automatically pruned!
        now_box[0] += 7_000.0
        st2 = tracker.status()
        self.assertEqual(st2.used, 2)
        self.assertNotIn("bullet", st2.speed_breakdown)

        # Rate-limit signal forces critical tier immediately until retry window passes.
        tracker.note_rate_limited(300.0)
        st_rl = tracker.status()
        self.assertTrue(st_rl.rate_limited)
        self.assertEqual(st_rl.tier, "critical")
        self.assertEqual(st_rl.allowed_bot_speeds, ("classical",))

        now_box[0] += 301.0
        st_after = tracker.status()
        self.assertFalse(st_after.rate_limited)
        self.assertEqual(st_after.tier, "normal")

    def test_four_tier_escalation_and_effective_matchmaking_configs(self) -> None:
        class _FakeConfig:
            def __init__(self, parameters: dict[str, object]) -> None:
                self.config = parameters

            def __getattr__(self, name: str) -> object:
                val = self.config.get(name)
                return _FakeConfig(val) if isinstance(val, dict) else val

            def keys(self) -> list[str]:
                return list(self.config.keys())

            def lookup(self, name: str) -> object:
                val = self.config.get(name)
                return _FakeConfig(val) if isinstance(val, dict) else val

            def __or__(self, other: object) -> "_FakeConfig":
                other_dict = other.config if isinstance(other, _FakeConfig) else other
                assert isinstance(other_dict, dict)
                return _FakeConfig(self.config | other_dict)

        base_cfg = _FakeConfig(
            {
                "allow_during_games": True,
                "challenge_initial_time": [180, 300],
                "challenge_increment": [0, 2, 3],
                "opponent_min_rating": 0,
                "opponent_max_rating": 4000,
                "overrides": {
                    "bullet": {"challenge_initial_time": [60, 120], "challenge_increment": [0, 1]},
                    "rapid": {"challenge_initial_time": [600, 900], "challenge_increment": [0, 5, 10]},
                    "classical": {"challenge_initial_time": [1800], "challenge_increment": [0, 15, 20]},
                },
            }
        )

        def no_network(*args: object, **kwargs: object) -> tuple[int, str, dict[str, str]]:  # noqa: ARG001
            raise AssertionError("unexpected network call")

        tracker = koi_draw_policy.BotQuotaTracker(
            base_url="https://lichess.org",
            token="tok",
            username="koi_engine",
            request_fn=no_network,
            now_fn=lambda: 1_700_000_000.0,
        )

        # Tier 1: 0..49 -> normal (config untouched).
        for i in range(49):
            tracker.record_bot_game(f"g{i}", speed="blitz")
        st_normal = tracker.status()
        self.assertEqual(st_normal.tier, "normal")
        self.assertEqual(st_normal.allowed_bot_speeds, ("bullet", "blitz", "rapid", "classical"))
        eff_normal = koi_draw_policy.build_effective_matchmaking_config(base_cfg, st_normal)
        self.assertIs(eff_normal, base_cfg)

        # Tier 2: 50..69 -> moderate (no bullet; blitz 5+2/5+3 + rapid + classical).
        tracker.record_bot_game("g49", speed="blitz")
        st_mod = tracker.status()
        self.assertEqual(st_mod.tier, "moderate")
        self.assertEqual(st_mod.allowed_bot_speeds, ("blitz", "rapid", "classical"))
        eff_mod = koi_draw_policy.build_effective_matchmaking_config(base_cfg, st_mod)
        self.assertEqual(eff_mod.challenge_initial_time, [300])
        self.assertEqual(eff_mod.challenge_increment, [2, 3])
        self.assertEqual(sorted(eff_mod.overrides.keys()), ["classical", "rapid"])
        self.assertEqual(eff_mod.opponent_max_rating, 4000)

        # Tier 3: 70..84 -> conserve (no bullet, no blitz; 2/3 classical, 1/3 rapid).
        for i in range(50, 70):
            tracker.record_bot_game(f"g{i}", speed="rapid")
        st_cons = tracker.status()
        self.assertEqual(st_cons.tier, "conserve")
        self.assertEqual(st_cons.allowed_bot_speeds, ("rapid", "classical"))
        eff_cons = koi_draw_policy.build_effective_matchmaking_config(base_cfg, st_cons)
        self.assertEqual(eff_cons.challenge_initial_time, [600, 900])
        self.assertEqual(sorted(eff_cons.overrides.keys()), ["classical", "classical_long"])

        # Tier 4: 85..100 -> critical (classical only, no overrides).
        for i in range(70, 85):
            tracker.record_bot_game(f"g{i}", speed="classical")
        st_crit = tracker.status()
        self.assertEqual(st_crit.tier, "critical")
        self.assertEqual(st_crit.allowed_bot_speeds, ("classical",))
        eff_crit = koi_draw_policy.build_effective_matchmaking_config(base_cfg, st_crit)
        self.assertEqual(eff_crit.challenge_initial_time, [1800, 2700])
        self.assertEqual(eff_crit.challenge_increment, [15, 20])
        self.assertEqual(eff_crit.overrides.keys(), [])

    def test_matchmaking_choose_opponent_swaps_and_restores_config_and_records_events(self) -> None:
        class _FakeConfig:
            def __init__(self, parameters: dict[str, object]) -> None:
                self.config = parameters

            def __getattr__(self, name: str) -> object:
                val = self.config.get(name)
                return _FakeConfig(val) if isinstance(val, dict) else val

            def keys(self) -> list[str]:
                return list(self.config.keys())

        observed_in_choose: list[tuple[list[int], list[str]]] = []

        class _MockMM:
            def __init__(self, li: object, config: object, user_profile: object) -> None:  # noqa: ARG002
                self.matchmaking_cfg = config.matchmaking  # type: ignore[attr-defined]
                self.challenge_id = "out123"
                self.max_wait_time = datetime.timedelta(minutes=10)

            def challenge(self, active_games: dict[str, str], challenge_queue: list[object], max_bot_games: int) -> None:  # noqa: ARG002
                return None

            def choose_opponent(self) -> tuple[str, int, int, int, str, str]:
                observed_in_choose.append(
                    (
                        list(self.matchmaking_cfg.challenge_initial_time),
                        list(self.matchmaking_cfg.overrides.keys()),
                    )
                )
                return ("SomeBot", 1800, 15, 0, "standard", "rated")

            def accepted_challenge(self, event: dict[str, object], active_games: dict[str, str]) -> None:  # noqa: ARG002
                self.challenge_id = ""

            def handle_challenge_error_response(self, response: dict[str, object], username: str) -> None:  # noqa: ARG002
                return None

        tracker = koi_draw_policy.BotQuotaTracker(
            base_url="https://lichess.org",
            token="tok",
            username="koi_engine",
            request_fn=lambda *a, **kw: (503, "", {}),
            now_fn=lambda: 1_700_000_000.0,
        )
        for i in range(86):
            tracker.record_bot_game(f"seed{i}", speed="blitz")

        fake_mod = types.SimpleNamespace(Matchmaking=_MockMM)
        koi_draw_policy.install_lichess_bot_matchmaking_hook(
            fake_mod,
            tournament_config=koi_draw_policy.KoiTournamentConfig(enabled=False),
            quota_tracker=tracker,
        )

        orig_mm_cfg = _FakeConfig(
            {
                "allow_during_games": True,
                "challenge_initial_time": [180, 300],
                "challenge_increment": [0, 2, 3],
                "overrides": {
                    "bullet": {"challenge_initial_time": [60], "challenge_increment": [0]},
                },
            }
        )
        cfg = types.SimpleNamespace(
            challenge=types.SimpleNamespace(concurrency=4),
            matchmaking=orig_mm_cfg,
        )
        mm = _MockMM(None, cfg, {})

        # choose_opponent sees classical-only critical config AND restores orig_mm_cfg after returning.
        mm.choose_opponent()
        self.assertEqual(observed_in_choose, [([1800, 2700], [])])
        self.assertIs(mm.matchmaking_cfg, orig_mm_cfg)

        # accepted_challenge records outgoing bot game, ignores arena game, and ignores human game.
        mm.accepted_challenge(
            {"game": {"id": "out123", "source": "friend", "speed": "classical", "opponent": {"username": "OtherBot"}}},
            {},
        )
        self.assertEqual(tracker.status().used, 87)

        mm.accepted_challenge(
            {"game": {"id": "arena99", "source": "arena", "speed": "rapid", "opponent": {"title": "BOT", "username": "ArenaBot"}}},
            {},
        )
        self.assertEqual(tracker.status().used, 87)

        mm.accepted_challenge(
            {"game": {"id": "hum99", "source": "friend", "speed": "bullet", "opponent": {"username": "HumanPlayer"}}},
            {},
        )
        self.assertEqual(tracker.status().used, 87)

        # handle_challenge_error_response escalates tracker on bot_is_rate_limited.
        mm.handle_challenge_error_response(
            {"bot_is_rate_limited": True, "rate_limit_timeout": datetime.timedelta(minutes=15)},
            "OtherBot",
        )
        self.assertTrue(tracker.status().rate_limited)

    def test_incoming_challenge_hook_paces_bots_preserves_humans_sorts_and_records(self) -> None:
        declined: list[tuple[str, str]] = []
        accepted: list[str] = []
        handled_by_upstream: list[str] = []

        class _FakeLi:
            def decline_challenge(self, cid: str, reason: str = "generic") -> None:
                declined.append((cid, reason))

            def accept_challenge(self, cid: str) -> None:
                accepted.append(cid)

        class _FakeChallenger:
            def __init__(self, name: str, *, is_bot: bool, rating: int = 2200) -> None:
                self.name = name
                self.is_bot = is_bot
                self.rating = rating

        class _FakeChallenge:
            def __init__(
                self,
                cid: str,
                name: str,
                *,
                is_bot: bool,
                speed: str,
                score: int = 2200,
                from_self: bool = False,
            ) -> None:
                self.id = cid
                self.challenger = _FakeChallenger(name, is_bot=is_bot, rating=score)
                self.speed = speed
                self._score = score
                self.from_self = from_self

            def score(self) -> int:
                return self._score

        def orig_handle_challenge(
            event: dict[str, object],
            li: object,  # noqa: ARG001
            challenge_queue: list[object],  # noqa: ARG001
            challenge_config: object,  # noqa: ARG001
            user_profile: object,  # noqa: ARG001
            recent_bot_challenges: object,  # noqa: ARG001
            online_block_list: object,  # noqa: ARG001
        ) -> None:
            ch = event["challenge"]  # type: ignore[index]
            handled_by_upstream.append(str(ch["id"]))  # type: ignore[index]

        def orig_sort_challenges(challenge_queue: list[_FakeChallenge], challenge_config: object) -> None:  # noqa: ARG001
            challenge_queue.sort(key=lambda c: c.score(), reverse=True)

        def orig_accept_challenges(
            li: _FakeLi,
            challenge_queue: list[_FakeChallenge],
            active_games: dict[str, str],
            max_games: int,
            max_bot_games: int,  # noqa: ARG001
        ) -> None:
            while len(active_games) < max_games and challenge_queue:
                ch = challenge_queue.pop(0)
                li.accept_challenge(ch.id)
                active_games[ch.id] = ch.challenger.name

        tracker = koi_draw_policy.BotQuotaTracker(
            base_url="https://lichess.org",
            token="tok",
            username="koi_engine",
            request_fn=lambda *a, **kw: (503, "", {}),
            now_fn=lambda: 1_700_000_000.0,
        )
        # Seed 72 games -> tier=conserve (allowed_bot_speeds=("rapid", "classical")).
        for i in range(72):
            tracker.record_bot_game(f"seed{i}", speed="blitz")

        fake_lb = types.SimpleNamespace(
            handle_challenge=orig_handle_challenge,
            sort_challenges=orig_sort_challenges,
            accept_challenges=orig_accept_challenges,
        )
        koi_draw_policy.install_lichess_bot_quota_challenge_hook(
            fake_lb,
            tracker_getter=lambda: tracker,
        )
        # Idempotent second install does not double-wrap.
        koi_draw_policy.install_lichess_bot_quota_challenge_hook(
            fake_lb,
            tracker_getter=lambda: tracker,
        )

        li = _FakeLi()
        profile = {"username": "koi_engine"}

        # 1) Incoming BOT bullet & blitz at conserve tier -> declined immediately with tooFast.
        for cid, spd in (("botBul", "bullet"), ("botBlz", "blitz")):
            fake_lb.handle_challenge(
                {"challenge": {"id": cid, "speed": spd, "challenger": {"name": "FastBot", "title": "BOT"}}},
                li,
                [],
                None,
                profile,
                {},
                None,
            )
        self.assertEqual(declined, [("botBul", "tooFast"), ("botBlz", "tooFast")])
        self.assertEqual(handled_by_upstream, [])

        # 2) Incoming BOT rapid & classical at conserve tier -> passed to upstream!
        for cid, spd in (("botRap", "rapid"), ("botCls", "classical")):
            fake_lb.handle_challenge(
                {"challenge": {"id": cid, "speed": spd, "challenger": {"name": "SlowBot", "title": "BOT"}}},
                li,
                [],
                None,
                profile,
                {},
                None,
            )
        self.assertEqual(handled_by_upstream, ["botRap", "botCls"])

        # 3) Incoming HUMAN bullet EVEN AT CRITICAL (95/100) -> ALWAYS allowed!
        for i in range(72, 95):
            tracker.record_bot_game(f"seed{i}", speed="rapid")
        self.assertEqual(tracker.status().tier, "critical")
        fake_lb.handle_challenge(
            {"challenge": {"id": "humBul", "speed": "bullet", "challenger": {"name": "Alice", "title": None}}},
            li,
            [],
            None,
            profile,
            {},
            None,
        )
        self.assertIn("humBul", handled_by_upstream)
        self.assertNotIn(("humBul", "tooFast"), declined)

        # 4) sort_challenges stably prefers slower bots WITHOUT pushing humans back!
        queue = [
            _FakeChallenge("b_rap", "BotRapid", is_bot=True, speed="rapid", score=2700),
            _FakeChallenge("h_bul", "HumanAlice", is_bot=False, speed="bullet", score=2500),
            _FakeChallenge("b_cls", "BotClassical", is_bot=True, speed="classical", score=2300),
        ]
        fake_lb.sort_challenges(queue, None)
        # Upstream sorted by score: [b_rap(2700), h_bul(2500), b_cls(2300)].
        # Bot subsequence stably reordered slower-first -> [b_cls, h_bul, b_rap]!
        self.assertEqual([c.id for c in queue], ["b_cls", "h_bul", "b_rap"])

        # 5) accept_challenges declines stale queued disallowed bot challenges at critical,
        #    accepts allowed classical bot AND human bullet, and records ONLY the bot game!
        active_games: dict[str, str] = {}
        declined.clear()
        accepted.clear()
        fake_lb.accept_challenges(li, queue, active_games, 4, 4)
        self.assertEqual(declined, [("b_rap", "tooFast")])
        self.assertEqual(accepted, ["b_cls", "h_bul"])
        self.assertEqual(tracker.status().used, 96)  # 95 + b_cls (human h_bul NOT counted!)


class KoiHumanGamePolicyTests(unittest.TestCase):
    def test_build_resource_config_from_env_reads_human_light_profile(self) -> None:
        keys = (
            "KOI_BOT_HUMAN_LIGHT_MODE",
            "KOI_BOT_HUMAN_THREADS",
            "KOI_BOT_HUMAN_HASH",
            "KOI_BOT_HUMAN_PONDER",
            "KOI_BOT_HUMAN_NICE",
        )
        saved = {k: os.environ.get(k) for k in keys}
        try:
            os.environ["KOI_BOT_HUMAN_LIGHT_MODE"] = "true"
            os.environ["KOI_BOT_HUMAN_THREADS"] = "1"
            os.environ["KOI_BOT_HUMAN_HASH"] = "32"
            os.environ["KOI_BOT_HUMAN_PONDER"] = "false"
            os.environ["KOI_BOT_HUMAN_NICE"] = "12"
            cfg = koi_draw_policy.build_resource_config_from_env()
            self.assertTrue(cfg.human_light_mode)
            self.assertEqual(cfg.human_threads, 1)
            self.assertEqual(cfg.human_hash_mb, 32)
            self.assertFalse(cfg.human_ponder)
            self.assertEqual(cfg.human_nice, 12)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_human_game_uses_light_hardware_disables_ponder_and_isolates_bot_scaler(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koi-human-light-") as tmp:
            alive_pids = {6001, 6002}
            reg = koi_draw_policy.ActiveEngineRegistry(tmp, pid_alive_fn=lambda pid: pid in alive_pids)
            niced_calls: list[tuple[int, int]] = []

            class _FakeDrawCfg:
                offer_draw_enabled = False
                offer_draw_moves = 8
                offer_draw_pieces = 8

            class _FakeSimpleEngine:
                def __init__(self) -> None:
                    self.reconfigs: list[dict[str, object]] = []

                def configure(self, opts: dict[str, object]) -> None:
                    self.reconfigs.append(dict(opts))

            class _MockWrapper:
                def __init__(self, pid: int) -> None:
                    self._pid = pid
                    self.draw_or_resign = _FakeDrawCfg()
                    self.engine = _FakeSimpleEngine()
                    self.initial_opts: dict[str, object] = {}
                    self.seen_ponders: list[bool] = []

                def get_pid(self) -> str:
                    return str(self._pid)

                def configure(self, options: dict[str, object], game: object) -> None:  # noqa: ARG002
                    self.initial_opts = dict(options)

                def offer_draw_or_resign(self, result: _FakePlayResult, board: _FakeBoard) -> _FakePlayResult:  # noqa: ARG002
                    return result

                def search(
                    self,
                    board: _FakeBoard,
                    time_limit: object,  # noqa: ARG002
                    ponder: bool,
                    draw_offered: bool,  # noqa: ARG002
                    root_moves: object,  # noqa: ARG002
                ) -> _FakePlayResult:
                    self.seen_ponders.append(bool(ponder))
                    return self.offer_draw_or_resign(
                        _FakePlayResult("e2e4", {"score": _FakeScore(20), "depth": 12}), board
                    )

                def quit(self) -> None:
                    return None

            fake_module = types.SimpleNamespace(EngineWrapper=_MockWrapper)
            koi_draw_policy.install_lichess_bot_draw_hook(
                fake_module,
                resource_config=koi_draw_policy.KoiResourceConfig(
                    enabled=True,
                    solo_threads=4,
                    solo_hash_mb=512,
                    concurrent_threads=2,
                    concurrent_hash_mb=256,
                    quad_threads=1,
                    quad_hash_mb=128,
                    human_light_mode=True,
                    human_threads=1,
                    human_hash_mb=64,
                    human_ponder=False,
                    human_nice=10,
                ),
                registry=reg,
                set_nice_fn=lambda pid, nice: (niced_calls.append((pid, nice)), True)[1],
            )

            base_opts = {"Threads": 1, "Hash": 128, "Contempt": 50}
            board = _FakeBoard(pieces=28, halfmove_clock=0, plies=12)
            board.turn = True  # type: ignore[attr-defined]
            limit = types.SimpleNamespace(white_clock=300.0, black_clock=300.0)

            human_game = types.SimpleNamespace(
                opponent=types.SimpleNamespace(name="HumanAlice", is_bot=False)
            )
            bot_game = types.SimpleNamespace(
                opponent=types.SimpleNamespace(name="StrongBot", is_bot=True)
            )

            # Solo human game stays on lightweight 1T/64MB, nice +10, ponder=False,
            # and does NOT register in the bot engine registry!
            gh = _MockWrapper(6001)
            gh.configure(base_opts, human_game)
            self.assertEqual(gh.initial_opts["Threads"], 1)
            self.assertEqual(gh.initial_opts["Hash"], 64)
            self.assertEqual(niced_calls, [(6001, 10)])
            self.assertFalse((pathlib.Path(tmp) / "6001").exists())

            gh.search(board, limit, True, False, None)
            self.assertEqual(gh.seen_ponders, [False])
            self.assertEqual(gh.engine.reconfigs, [])

            # Bot game starting alongside the human game still gets full solo-bot
            # 4T/512MB, keeps ponder=True, and is NOT niced!
            gb = _MockWrapper(6002)
            gb.configure(base_opts, bot_game)
            self.assertEqual(gb.initial_opts["Threads"], 4)
            self.assertEqual(gb.initial_opts["Hash"], 512)
            self.assertEqual(niced_calls, [(6001, 10)])
            gb.search(board, limit, True, False, None)
            self.assertEqual(gb.seen_ponders, [True])
            self.assertEqual(gb.engine.reconfigs, [])

            # Human game finishing causes ZERO TT wipes / reconfigs in the bot game.
            gh.quit()
            gb.search(board, limit, True, False, None)
            self.assertEqual(gb.engine.reconfigs, [])
            gb.quit()

    def test_human_challenges_bypass_full_bot_slots_and_matchmaking_respects_bot_cap(self) -> None:
        saved_bots = set(koi_draw_policy._KNOWN_BOT_NAMES_LOWER)
        try:
            koi_draw_policy._KNOWN_BOT_NAMES_LOWER.clear()

            # 1) accept_challenges bubbles humans ahead of blocked bots when bot slots are full.
            accepted: list[str] = []

            class _FakeLi:
                def accept_challenge(self, cid: str) -> None:
                    accepted.append(cid)

                def decline_challenge(self, cid: str, reason: str = "generic") -> None:  # noqa: ARG002
                    return None

            class _FakeCh:
                def __init__(self, cid: str, name: str, *, is_bot: bool, speed: str) -> None:
                    self.id = cid
                    self.challenger = types.SimpleNamespace(name=name, is_bot=is_bot)
                    self.speed = speed
                    self.from_self = False

            def orig_accept(
                li: _FakeLi,
                queue: list[_FakeCh],
                active: dict[str, str],
                max_games: int,
                max_bot_games: int,
            ) -> None:
                # Faithfully mirrors upstream lichess-bot's break-on-first-bot behavior.
                while len(active) < max_games and queue:
                    ch = queue[0]
                    if ch.challenger.is_bot and koi_draw_policy._count_known_bot_games(active) >= max_bot_games:
                        break
                    queue.pop(0)
                    li.accept_challenge(ch.id)
                    active[ch.id] = ch.challenger.name

            tracker = koi_draw_policy.BotQuotaTracker(
                base_url="https://lichess.org",
                token="tok",
                username="koi_engine",
                request_fn=lambda *a, **kw: (503, "", {}),
                now_fn=lambda: 1_700_000_000.0,
            )
            fake_lb = types.SimpleNamespace(
                handle_challenge=lambda *a, **kw: None,
                sort_challenges=lambda q, c: None,
                accept_challenges=orig_accept,
            )
            koi_draw_policy.install_lichess_bot_quota_challenge_hook(
                fake_lb,
                tracker_getter=lambda: tracker,
            )

            for b in ("BotOne", "BotTwo", "BotThree", "BotFour"):
                koi_draw_policy._register_known_bot_username(b)
            active_games = {
                "g1": "BotOne",
                "g2": "BotTwo",
                "g3": "BotThree",
                "g4": "BotFour",
            }
            # BotFive sits ahead of HumanBob in queue; bot slots (4/4) are full while
            # total concurrency (8) has 4 slots reserved for humans.
            queue = [
                _FakeCh("bot5", "BotFive", is_bot=True, speed="classical"),
                _FakeCh("hum1", "HumanBob", is_bot=False, speed="bullet"),
            ]
            fake_lb.accept_challenges(_FakeLi(), queue, active_games, max_games=8, max_bot_games=4)
            self.assertEqual(accepted, ["hum1"])
            self.assertEqual([c.id for c in queue], ["bot5"])
            self.assertEqual(tracker.status().used, 0)

            # 2) Matchmaking registers chosen bot names and stops challenging at max_bot_games
            #    so reserved human slots stay free.
            mm_calls: list[int] = []

            class _MockMM:
                def __init__(self, li: object, config: object, user_profile: object) -> None:  # noqa: ARG002
                    self.matchmaking_cfg = config.matchmaking  # type: ignore[attr-defined]
                    self.max_wait_time = datetime.timedelta(minutes=10)

                def choose_opponent(self) -> tuple[str, int, int, int, str, str]:
                    return ("FreshBot", 600, 5, 0, "standard", "rated")

                def challenge(
                    self,
                    active: dict[str, str],  # noqa: ARG002
                    q: list[object],  # noqa: ARG002
                    max_bot_games: int,
                ) -> None:
                    mm_calls.append(max_bot_games)

            fake_mm = types.SimpleNamespace(Matchmaking=_MockMM)
            koi_draw_policy.install_lichess_bot_matchmaking_hook(
                fake_mm,
                tournament_config=koi_draw_policy.KoiTournamentConfig(enabled=False),
                quota_tracker=tracker,
            )
            mm = _MockMM(
                None,
                types.SimpleNamespace(
                    challenge=types.SimpleNamespace(concurrency=8),
                    matchmaking=types.SimpleNamespace(allow_during_games=True),
                ),
                {},
            )
            # choose_opponent registers FreshBot so count_bot_games sees it.
            mm.choose_opponent()
            self.assertTrue(koi_draw_policy._is_known_bot_username("FreshBot"))

            # 4 known bots + 1 human (5/8 total, 4/4 bots) -> matchmaking MUST NOT challenge!
            mm.challenge(active_games, [], max_bot_games=4)
            self.assertEqual(mm_calls, [])

            # 3 known bots + 1 human (4/8 total, 3/4 bots) -> matchmaking proceeds cleanly!
            three_bots_one_human = {"g1": "BotOne", "g2": "BotTwo", "g3": "FreshBot", "h1": "HumanBob"}
            mm.challenge(three_bots_one_human, [], max_bot_games=4)
            self.assertEqual(mm_calls, [4])
        finally:
            koi_draw_policy._KNOWN_BOT_NAMES_LOWER.clear()
            koi_draw_policy._KNOWN_BOT_NAMES_LOWER.update(saved_bots)


class KoiSmartGovernorTests(unittest.TestCase):
    def test_tournament_prep_drain_and_active_phases_reserve_games_while_keeping_humans_open(self) -> None:
        now_box = [1_700_000_000.0]
        with tempfile.TemporaryDirectory(prefix="koi-tour-gov-") as tmp:
            store = koi_draw_policy.TournamentStateStore(pathlib.Path(tmp) / "state.json")
            mgr = koi_draw_policy.KoiTournamentManager(
                base_url="https://lichess.org",
                token="tok",
                username="koi_engine",
                config=koi_draw_policy.KoiTournamentConfig(
                    prep_window_s=2700,
                    drain_window_s=900,
                    exclusive_bots=True,
                ),
                request_fn=lambda *a, **kw: (503, "", {}),
                now_fn=lambda: now_box[0],
                state_store=store,
            )

            # Schedule a joined Arena starting in 60 minutes (3600s > prep_window_s 2700s -> normal).
            start_ts = now_box[0] + 3600.0
            with mgr._lock:
                mgr._record_upcoming_locked(
                    tid="arenaNext",
                    kind="arena",
                    name="Daily BOT Arena",
                    perf="rapid",
                    starts_at=start_ts,
                )
            st_norm = mgr.schedule_state()
            self.assertEqual(st_norm.phase, "normal")
            self.assertFalse(st_norm.pause_bot_challenges)
            self.assertIsNone(st_norm.max_bot_game_duration_s)

            # Advance to 25 minutes before start (1500s -> prep phase!).
            now_box[0] = start_ts - 1500.0
            st_prep = mgr.schedule_state()
            self.assertEqual(st_prep.phase, "prep")
            self.assertFalse(st_prep.pause_bot_challenges)
            self.assertAlmostEqual(st_prep.max_bot_game_duration_s or 0.0, 1500.0, places=1)

            # Incoming challenge hook in prep phase:
            # - Classical BOT (30+20 -> est 5600s > 1500s) -> declined with "later"
            # - Blitz BOT (3+2 -> est 560s <= 1500s) -> ALLOWED (finishes before tournament!)
            # - Classical HUMAN (30+20) -> ALWAYS ALLOWED!
            declined: list[tuple[str, str]] = []
            handled: list[str] = []

            class _FakeLi:
                def decline_challenge(self, cid: str, reason: str = "generic") -> None:
                    declined.append((cid, reason))

            fake_lb = types.SimpleNamespace(
                handle_challenge=lambda ev, *a: handled.append(ev["challenge"]["id"]),
                sort_challenges=lambda q, c: None,
                accept_challenges=lambda *a: None,
            )
            koi_draw_policy.install_lichess_bot_quota_challenge_hook(
                fake_lb,
                tracker_getter=lambda: None,
                tournament_getter=lambda: mgr,
            )
            li = _FakeLi()
            profile = {"username": "koi_engine"}

            fake_lb.handle_challenge(
                {
                    "challenge": {
                        "id": "botCls",
                        "speed": "classical",
                        "timeControl": {"limit": 1800, "increment": 20},
                        "challenger": {"name": "SlowBot", "title": "BOT"},
                    }
                },
                li,
                [],
                None,
                profile,
                {},
                None,
            )
            fake_lb.handle_challenge(
                {
                    "challenge": {
                        "id": "botBlz",
                        "speed": "blitz",
                        "timeControl": {"limit": 180, "increment": 2},
                        "challenger": {"name": "QuickBot", "title": "BOT"},
                    }
                },
                li,
                [],
                None,
                profile,
                {},
                None,
            )
            fake_lb.handle_challenge(
                {
                    "challenge": {
                        "id": "humCls",
                        "speed": "classical",
                        "timeControl": {"limit": 1800, "increment": 20},
                        "challenger": {"name": "HumanPlayer", "title": None},
                    }
                },
                li,
                [],
                None,
                profile,
                {},
                None,
            )
            self.assertEqual(declined, [("botCls", "later")])
            self.assertEqual(handled, ["botBlz", "humCls"])

            # Outgoing matchmaking config filtering in prep phase:
            # - Under critical quota (classical only), 30+15 doesn't fit in 1500s -> returns None (pauses!)
            crit_status = koi_draw_policy.BotQuotaStatus(
                used=88,
                limit=100,
                tier="critical",
                allowed_bot_speeds=("classical",),
                next_expiry_in_s=None,
                speed_breakdown={},
            )
            base_dict = {
                "challenge_initial_time": [180, 300],
                "challenge_increment": [0, 2, 3],
                "overrides": {
                    "bullet": {"challenge_initial_time": [60, 120], "challenge_increment": [0, 1]},
                    "classical": {"challenge_initial_time": [1800], "challenge_increment": [15, 20]},
                },
            }
            self.assertIsNone(
                koi_draw_policy.build_effective_matchmaking_config(
                    base_dict, crit_status, max_game_duration_s=1500.0
                )
            )
            # - Under normal quota, blitz+bullet fit in 1500s while classical is stripped!
            norm_status = koi_draw_policy.BotQuotaStatus(
                used=10,
                limit=100,
                tier="normal",
                allowed_bot_speeds=("bullet", "blitz", "rapid", "classical"),
                next_expiry_in_s=None,
                speed_breakdown={},
            )
            filtered = koi_draw_policy.build_effective_matchmaking_config(
                base_dict, norm_status, max_game_duration_s=1500.0
            )
            self.assertIsNotNone(filtered)
            self.assertNotIn("classical", filtered["overrides"])
            self.assertIn("bullet", filtered["overrides"])

            # Advance to 10 minutes before start (600s <= drain_window_s 900s -> drain phase!).
            now_box[0] = start_ts - 600.0
            st_drain = mgr.schedule_state()
            self.assertEqual(st_drain.phase, "drain")
            self.assertTrue(st_drain.pause_bot_challenges)

            # In drain phase, EVEN a fast 1+0 bullet BOT is declined ("later"), while HUMAN is accepted!
            declined.clear()
            handled.clear()
            fake_lb.handle_challenge(
                {
                    "challenge": {
                        "id": "botBul",
                        "speed": "bullet",
                        "timeControl": {"limit": 60, "increment": 0},
                        "challenger": {"name": "BulletBot", "title": "BOT"},
                    }
                },
                li,
                [],
                None,
                profile,
                {},
                None,
            )
            fake_lb.handle_challenge(
                {
                    "challenge": {
                        "id": "humBul",
                        "speed": "bullet",
                        "timeControl": {"limit": 60, "increment": 0},
                        "challenger": {"name": "HumanQuick", "title": None},
                    }
                },
                li,
                [],
                None,
                profile,
                {},
                None,
            )
            self.assertEqual(declined, [("botBul", "later")])
            self.assertEqual(handled, ["humBul"])

            # Active Swiss tournament ALSO triggers phase="active" and has_active_tournament=True!
            with mgr._lock:
                mgr._active_swiss["swiss1"] = {"id": "swiss1", "kind": "swiss", "name": "Bot Swiss", "perf": "rapid"}
            self.assertTrue(mgr.has_active_tournament)
            self.assertEqual(mgr.schedule_state().phase, "active")
            self.assertTrue(mgr.schedule_state().pause_bot_challenges)

    def test_tournament_priority_compute_leftover_bot_yield_and_dynamic_contempt(self) -> None:
        # 1) Dynamic contempt curve checks.
        self.assertEqual(koi_draw_policy.compute_dynamic_contempt(2600, 3100, base_contempt=50), 0)
        self.assertEqual(koi_draw_policy.compute_dynamic_contempt(2600, 2700, base_contempt=50), 15)
        self.assertEqual(koi_draw_policy.compute_dynamic_contempt(2600, 2550, base_contempt=50), 30)
        self.assertEqual(koi_draw_policy.compute_dynamic_contempt(2600, 2000, base_contempt=50), 50)
        self.assertEqual(koi_draw_policy.compute_dynamic_contempt(None, 3000, base_contempt=50), 50)

        with tempfile.TemporaryDirectory(prefix="koi-tour-prio-") as tmp:
            alive_pids = {7001, 7002, 7003}
            reg = koi_draw_policy.ActiveEngineRegistry(tmp, pid_alive_fn=lambda pid: pid in alive_pids)
            store = koi_draw_policy.TournamentStateStore(pathlib.Path(tmp) / "state.json")
            store.record_tournament_game("tourGame1")
            niced: list[tuple[int, int]] = []

            class _FakeDrawCfg:
                offer_draw_enabled = False
                offer_draw_moves = 8
                offer_draw_pieces = 8

            class _FakeSimpleEngine:
                def __init__(self) -> None:
                    self.reconfigs: list[dict[str, object]] = []

                def configure(self, opts: dict[str, object]) -> None:
                    self.reconfigs.append(dict(opts))

            class _MockWrapper:
                def __init__(self, pid: int) -> None:
                    self._pid = pid
                    self.draw_or_resign = _FakeDrawCfg()
                    self.engine = _FakeSimpleEngine()
                    self.initial_opts: dict[str, object] = {}

                def get_pid(self) -> str:
                    return str(self._pid)

                def configure(self, options: dict[str, object], game: object) -> None:  # noqa: ARG002
                    self.initial_opts = dict(options)

                def offer_draw_or_resign(self, result: _FakePlayResult, board: _FakeBoard) -> _FakePlayResult:  # noqa: ARG002
                    return result

                def search(
                    self,
                    board: _FakeBoard,
                    time_limit: object,  # noqa: ARG002
                    ponder: bool,  # noqa: ARG002
                    draw_offered: bool,  # noqa: ARG002
                    root_moves: object,  # noqa: ARG002
                ) -> _FakePlayResult:
                    return self.offer_draw_or_resign(
                        _FakePlayResult("e2e4", {"score": _FakeScore(0), "depth": 12}), board
                    )

                def quit(self) -> None:
                    return None

            fake_mod = types.SimpleNamespace(EngineWrapper=_MockWrapper)
            koi_draw_policy.install_lichess_bot_draw_hook(
                fake_mod,
                resource_config=koi_draw_policy.KoiResourceConfig(
                    enabled=True,
                    solo_threads=4,
                    solo_hash_mb=512,
                    tournament_threads=4,
                    tournament_hash_mb=512,
                    tournament_yield_threads=1,
                    tournament_yield_hash_mb=128,
                    tournament_yield_nice=5,
                    dynamic_contempt=True,
                ),
                registry=reg,
                set_nice_fn=lambda pid, nice: (niced.append((pid, nice)), True)[1],
                tournament_state=store,
            )

            base_opts = {"Threads": 1, "Hash": 128, "Contempt": 50}
            board = _FakeBoard(pieces=28, halfmove_clock=0, plies=12)
            board.turn = True  # type: ignore[attr-defined]
            limit = types.SimpleNamespace(white_clock=300.0, black_clock=300.0)

            # 1) Regular bot game starts solo against weaker bot -> 4T/512MB, Contempt=50.
            reg_bot = _MockWrapper(7001)
            reg_game = types.SimpleNamespace(
                id="regBot1",
                me=types.SimpleNamespace(rating=2600, is_bot=True),
                opponent=types.SimpleNamespace(name="WeakBot", rating=1900, is_bot=True),
            )
            reg_bot.configure(base_opts, reg_game)
            self.assertEqual(reg_bot.initial_opts["Threads"], 4)
            self.assertEqual(reg_bot.initial_opts["Hash"], 512)
            self.assertEqual(reg_bot.initial_opts["Contempt"], 50)

            # 2) Tournament game starts vs 3100 Stockfish bot -> gets priority 3T/384MB
            #    (reserving 1T/128MB for the finishing regular bot) AND Contempt=0!
            tour_bot = _MockWrapper(7002)
            tour_game = types.SimpleNamespace(
                id="tourGame1",
                me=types.SimpleNamespace(rating=2600, is_bot=True),
                opponent=types.SimpleNamespace(name="StockfishBot", rating=3100, is_bot=True),
            )
            tour_bot.configure(base_opts, tour_game)
            self.assertEqual(tour_bot.initial_opts["Threads"], 3)
            self.assertEqual(tour_bot.initial_opts["Hash"], 384)
            self.assertEqual(tour_bot.initial_opts["Contempt"], 0)
            self.assertEqual(tour_bot._koi_contempt_cp, 0)

            # 3) On regular bot's next move, it auto-yields to 1T/128MB + nice +5!
            reg_bot.search(board, limit, True, False, None)
            self.assertEqual(reg_bot.engine.reconfigs, [{"Threads": 1, "Hash": 128}])
            self.assertIn((7001, 5), niced)

            # 4) Human game starting alongside tournament gets light 1T/64MB + nice +10
            #    and does NOT reduce tournament game's compute!
            hum_bot = _MockWrapper(7003)
            hum_game = types.SimpleNamespace(
                id="humGame1",
                me=types.SimpleNamespace(rating=2600, is_bot=True),
                opponent=types.SimpleNamespace(name="HumanAlice", rating=1500, is_bot=False),
            )
            hum_bot.configure(base_opts, hum_game)
            self.assertEqual(hum_bot.initial_opts["Threads"], 1)
            self.assertEqual(hum_bot.initial_opts["Hash"], 64)
            self.assertIn((7003, 10), niced)

            # 5) Regular bot finishes -> tournament game auto-promotes to FULL 4T/512MB!
            reg_bot.quit()
            tour_bot.search(board, limit, True, False, None)
            self.assertEqual(tour_bot.engine.reconfigs, [{"Threads": 4, "Hash": 512}])
            tour_bot.quit()
            hum_bot.quit()

    def test_quota_smoothed_concurrency_reserve_buffer_exponential_backoff_and_flaky_cooldown(self) -> None:
        now_box = [1_700_000_000.0]
        tracker = koi_draw_policy.BotQuotaTracker(
            base_url="https://lichess.org",
            token="tok",
            username="koi_engine",
            config=koi_draw_policy.BotQuotaConfig(
                daily_limit=100,
                moderate_at=50,
                conserve_at=70,
                critical_at=85,
                reserve_slots=4,
            ),
            request_fn=lambda *a, **kw: (503, "", {}),
            now_fn=lambda: now_box[0],
        )

        # Smooth concurrency & wait ladder across tiers.
        st0 = tracker.status()
        self.assertEqual((st0.tier, st0.max_bot_concurrency, st0.min_challenge_wait_s), ("normal", 4, 60))

        for i in range(50):
            tracker.record_bot_game(f"m{i}", speed="blitz")
        st50 = tracker.status()
        self.assertEqual((st50.tier, st50.max_bot_concurrency, st50.min_challenge_wait_s), ("moderate", 3, 120))

        for i in range(50, 70):
            tracker.record_bot_game(f"m{i}", speed="rapid")
        st70 = tracker.status()
        self.assertEqual((st70.tier, st70.max_bot_concurrency, st70.min_challenge_wait_s), ("conserve", 2, 240))
        eff70 = koi_draw_policy.build_effective_matchmaking_config({"rating_preference": "none"}, st70)
        self.assertEqual(eff70["rating_preference"], "high")

        for i in range(70, 93):
            tracker.record_bot_game(f"m{i}", speed="classical")
        st93 = tracker.status()
        self.assertEqual((st93.tier, st93.max_bot_concurrency, st93.min_challenge_wait_s), ("critical", 1, 360))
        self.assertFalse(st93.pause_outgoing_matchmaking)

        # >= 96/100 enters reserve buffer -> pauses outgoing matchmaking, still allows incoming classical bots.
        for i in range(93, 96):
            tracker.record_bot_game(f"m{i}", speed="classical")
        st96 = tracker.status()
        self.assertEqual(st96.tier, "reserve")
        self.assertEqual(st96.max_bot_concurrency, 0)
        self.assertTrue(st96.pause_outgoing_matchmaking)
        self.assertTrue(tracker.is_bot_challenge_allowed("classical", st96))
        self.assertFalse(tracker.is_bot_challenge_allowed("rapid", st96))

        # Exponential anti-429 backoff (180s -> 360s -> 720s), reset cleanly on success.
        rl_tracker = koi_draw_policy.BotQuotaTracker(
            base_url="https://lichess.org",
            token="tok",
            username="koi_engine",
            request_fn=lambda *a, **kw: (503, "", {}),
            now_fn=lambda: now_box[0],
        )
        rl_tracker.note_rate_limited(60.0)
        self.assertAlmostEqual(rl_tracker.status().rate_limit_remaining_s, 180.0, places=1)
        self.assertTrue(rl_tracker.status().pause_outgoing_matchmaking)
        rl_tracker.note_rate_limited(60.0)
        self.assertAlmostEqual(rl_tracker.status().rate_limit_remaining_s, 360.0, places=1)
        rl_tracker.note_challenge_succeeded()
        now_box[0] += 400.0
        rl_tracker.note_rate_limited(60.0)
        self.assertAlmostEqual(rl_tracker.status().rate_limit_remaining_s, 180.0, places=1)

        # FlakyOpponentTracker cools down after 2 cancels, expires after cooldown_s, resets on success.
        flaky = koi_draw_policy.FlakyOpponentTracker(
            threshold=2, window_s=1800.0, cooldown_s=1800.0, now_fn=lambda: now_box[0]
        )
        self.assertFalse(flaky.record_failure("DeadBot"))
        self.assertFalse(flaky.is_cooling_down("DeadBot"))
        self.assertTrue(flaky.record_failure("DeadBot"))
        self.assertTrue(flaky.is_cooling_down("DeadBot"))
        now_box[0] += 1801.0
        self.assertFalse(flaky.is_cooling_down("DeadBot"))
        flaky.record_failure("FlakyBot")
        flaky.record_success("FlakyBot")
        self.assertFalse(flaky.record_failure("FlakyBot"))


if __name__ == "__main__":
    unittest.main()
