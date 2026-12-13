"""Unit tests for koi_chess.engine.

The tests use a tiny scripted UCI engine (a Python script spawned with the
current interpreter) so they run without Stockfish.  A separate differential
harness compared the client against python-chess and the vendored Stockfish.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(ROOT / "tools" / "measurement"))

import koi_chess as chess  # noqa: E402
from koi_chess import engine  # noqa: E402

FAKE_ENGINE_SOURCE = '''\
import os
import sys
import time

log_path = sys.argv[1] if len(sys.argv) > 1 else None
scenario = os.environ.get("FAKE_SCENARIO", "cp")
ready_count = 0


def log(line):
    if log_path:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\\n")


for line in sys.stdin:
    line = line.strip()
    log(line)
    if line == "uci":
        print("id name Fake Koi", flush=True)
        print("option name Threads type spin default 1 min 1 max 64", flush=True)
        print("option name Hash type spin default 16 min 1 max 1024", flush=True)
        print("option name MultiPV type spin default 1 min 1 max 8", flush=True)
        print("option name UCI_ShowWDL type check default false", flush=True)
        print("uciok", flush=True)
    elif line == "isready":
        ready_count += 1
        if scenario == "chatter_ready" and ready_count > 1:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                print("info string busy chatter", flush=True)
                time.sleep(0.02)
        print("readyok", flush=True)
    elif line.startswith("setoption"):
        if scenario == "slow_multipv" and "MultiPV" in line:
            time.sleep(0.05)
    elif line == "go perft 1" and scenario == "perft":
        print("info string e2e4: 1", flush=True)
        print("info string d2d4: 1", flush=True)
        print("info string Nodes searched: 2", flush=True)
    elif line == "go perft 1" and scenario == "chatter_perft":
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            print("info string busy chatter", flush=True)
            time.sleep(0.02)
    elif line.startswith("go"):
        if scenario == "terminate":
            sys.exit(0)
        elif scenario == "stall_go":
            print("info depth 1 score cp 10", flush=True)
            time.sleep(2.0)
            print("bestmove e2e4", flush=True)
        elif scenario == "mate":
            print("info depth 5 seldepth 7 score mate 2 pv g1d4 h8g8", flush=True)
            print("bestmove g1d4", flush=True)
        elif scenario == "negative":
            print("info depth 4 score cp -30 nodes 900 pv e7e5", flush=True)
            print("bestmove e7e5", flush=True)
        elif scenario == "nomove":
            print("info depth 1 score cp 0", flush=True)
            print("bestmove 0000", flush=True)
        elif scenario == "trailing_info":
            print("info depth 3 seldepth 5 score cp 42 nodes 1234 pv e2e4 e7e5", flush=True)
            print("info currmove d2d4 currmovenumber 2", flush=True)
            print("info string search complete", flush=True)
            print("bestmove e2e4", flush=True)
        elif scenario == "malformed_info":
            print("info depth bad nodes nan score cp inf pv e2e4", flush=True)
            print("info depth 2 score mate 1.5 pv d2d4", flush=True)
            print("info depth 4 score cp 17 nodes 321 pv g1f3", flush=True)
            print("bestmove g1f3", flush=True)
        elif scenario == "pv_with_tbhits":
            print(
                "info depth 6 seldepth 8 multipv 1 score cp 150 lowerbound nodes 5000 "
                "nps 100000 hashfull 12 time 50 pv e2e4 e7e5 tbhits 4",
                flush=True,
            )
            print("bestmove e2e4", flush=True)
        elif scenario == "flood_go":
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                print("info string fast flood", flush=True)
            print("bestmove e2e4", flush=True)
        else:
            print("info depth 3 seldepth 5 score cp 42 nodes 1234 pv e2e4 e7e5 g1f3", flush=True)
            print("bestmove e2e4 ponder e7e5", flush=True)
    elif line == "quit":
        if scenario == "ignore_quit":
            continue
        break
'''

BLACK_TO_MOVE_FEN = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


class FakeEngineMixin(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.log_path = Path(self._temp.name) / "commands.log"
        self.script_path = Path(self._temp.name) / "fake_engine.py"
        self.script_path.write_text(FAKE_ENGINE_SOURCE, encoding="utf-8")

    def spawn(self, scenario="cp"):
        environment = dict(os.environ)
        environment["FAKE_SCENARIO"] = scenario
        engine_instance = engine.SimpleEngine.popen_uci(
            [sys.executable, str(self.script_path), str(self.log_path)],
            env=environment,
        )
        self.addCleanup(engine_instance.quit)
        return engine_instance

    def commands(self):
        if not self.log_path.exists():
            return []
        return self.log_path.read_text(encoding="utf-8").splitlines()


class ScoreTests(unittest.TestCase):
    def test_cp_score(self):
        score = engine.Cp(42)
        self.assertEqual(score.cp, 42)
        self.assertEqual(score.score(), 42)
        self.assertFalse(score.is_mate())
        self.assertIsNone(score.mate())
        self.assertEqual(engine.Cp(42.0), score)
        self.assertEqual(hash(engine.Cp(42.0)), hash(score))
        self.assertEqual(-score, engine.Cp(-42))
        self.assertEqual(str(score), "+42")
        self.assertEqual(str(-score), "-42")
        self.assertEqual(str(engine.Cp(0)), "0")

    def test_mate_score(self):
        score = engine.Mate(2)
        self.assertEqual(score.moves, 2)
        self.assertEqual(score.mate(), 2)
        self.assertTrue(score.is_mate())
        self.assertIsNone(score.score())
        self.assertEqual(score.score(mate_score=100000), 99998)
        self.assertEqual(engine.Mate(-2).score(mate_score=100000), -99998)
        self.assertEqual(-score, engine.Mate(-2))
        self.assertEqual(hash(score), hash(engine.Mate(2)))
        self.assertEqual(str(score), "#+2")
        self.assertEqual(str(-score), "#-2")

    def test_pov_score_negation(self):
        score = engine.PovScore(engine.Cp(10), chess.WHITE)
        self.assertEqual(score.pov(chess.WHITE).score(), 10)
        self.assertEqual(score.pov(chess.BLACK).score(), -10)
        self.assertEqual(score.white().score(), 10)
        self.assertEqual(score.black().score(), -10)
        self.assertEqual(score, engine.PovScore(engine.Cp(-10), chess.BLACK))
        self.assertEqual(-score, engine.PovScore(engine.Cp(-10), chess.WHITE))
        mate = engine.PovScore(engine.Mate(2), chess.BLACK)
        self.assertTrue(mate.pov(chess.WHITE).is_mate())
        self.assertEqual(mate.pov(chess.WHITE).mate(), -2)


class LimitTests(unittest.TestCase):
    def test_depth_limit(self):
        self.assertEqual(engine.Limit(depth=9).go_command(), "go depth 9")

    def test_combined_limits(self):
        command = engine.Limit(depth=5, nodes=1000, movetime=250).go_command()
        self.assertEqual(command, "go depth 5 nodes 1000 movetime 250")

    def test_time_and_increment_limits(self):
        command = engine.Limit(time=10000, inc=100).go_command()
        self.assertEqual(command, "go time 10000 inc 100")

    def test_infinite_limit(self):
        self.assertEqual(engine.Limit(infinite=True).go_command(), "go infinite")

    def test_mate_limit(self):
        self.assertEqual(engine.Limit(mate=3).go_command(), "go mate 3")

    def test_empty_limit_is_rejected(self):
        with self.assertRaises(engine.EngineError):
            engine.Limit().go_command()

    def test_invalid_limit_values_are_rejected(self):
        for bad_limit in (
            engine.Limit(depth=-1),
            engine.Limit(nodes=-5),
            engine.Limit(movetime=-10),
            engine.Limit(time=-1),
            engine.Limit(inc=-1),
            engine.Limit(mate=-2),
            engine.Limit(depth=True),
            engine.Limit(movetime=float("nan")),
            engine.Limit(nodes=float("inf")),
            engine.Limit(depth="not-a-number"),
        ):
            with self.subTest(limit=bad_limit):
                with self.assertRaises(engine.EngineError):
                    bad_limit.go_command()


class EngineSessionTests(FakeEngineMixin):
    def test_handshake_and_configure(self):
        session = self.spawn()
        session.configure({"Threads": 2, "Hash": 64, "UCI_ShowWDL": False})
        commands = self.commands()
        self.assertIn("uci", commands)
        self.assertIn("setoption name Threads value 2", commands)
        self.assertIn("setoption name Hash value 64", commands)
        self.assertIn("setoption name UCI_ShowWDL value false", commands)
        self.assertEqual(commands[-1], "isready")

    def test_analyse_reports_score_pv_and_depth(self):
        session = self.spawn("cp")
        info = session.analyse(chess.Board(), engine.Limit(depth=3))
        self.assertEqual(info["depth"], 3)
        self.assertEqual(info["seldepth"], 5)
        self.assertEqual(info["nodes"], 1234)
        self.assertFalse(info["score"].is_mate())
        self.assertEqual(info["score"].pov(chess.WHITE).score(), 42)
        self.assertEqual([move.uci() for move in info["pv"]], ["e2e4", "e7e5", "g1f3"])
        commands = self.commands()
        self.assertTrue(any(command.startswith("position fen ") for command in commands))
        self.assertIn("go depth 3", commands)

    def test_analyse_reports_mate_scores(self):
        session = self.spawn("mate")
        info = session.analyse(chess.Board(), engine.Limit(depth=5))
        score = info["score"].pov(chess.WHITE)
        self.assertTrue(score.is_mate())
        self.assertEqual(score.mate(), 2)
        self.assertIsNone(score.score())
        self.assertEqual([move.uci() for move in info["pv"]], ["g1d4", "h8g8"])

    def test_analyse_score_is_relative_to_the_side_to_move(self):
        session = self.spawn("negative")
        board = chess.Board(BLACK_TO_MOVE_FEN)
        info = session.analyse(board, engine.Limit(depth=4))
        self.assertEqual(info["score"].pov(chess.BLACK).score(), -30)
        self.assertEqual(info["score"].pov(chess.WHITE).score(), 30)
        self.assertTrue(any(command.startswith("position fen rnbqkbnr") for command in self.commands()))

    def test_analyse_multipv_sets_the_option(self):
        session = self.spawn()
        session.analyse(chess.Board(), engine.Limit(depth=2), multipv=3)
        self.assertIn("setoption name MultiPV value 3", self.commands())

    def test_legal_moves_preserve_native_perft_order(self):
        session = self.spawn("perft")
        moves = session.legal_moves(chess.Board())
        self.assertEqual([move.uci() for move in moves], ["e2e4", "d2d4"])
        self.assertIn("go perft 1", self.commands())

    def test_play_returns_move_and_ponder(self):
        session = self.spawn("cp")
        result = session.play(chess.Board(), engine.Limit(depth=3))
        self.assertEqual(result.move.uci(), "e2e4")
        self.assertEqual(result.ponder.uci(), "e7e5")

    def test_play_returns_none_for_no_move(self):
        session = self.spawn("nomove")
        result = session.play(chess.Board(), engine.Limit(depth=1))
        self.assertIsNone(result.move)
        self.assertIsNone(result.ponder)

    def test_quit_is_idempotent(self):
        session = self.spawn()
        session.quit()
        session.quit()

    def test_context_manager_quits(self):
        with self.spawn() as session:
            self.assertIsInstance(session.analyse(chess.Board(), engine.Limit(depth=1)), dict)

    def test_missing_binary_raises_engine_error(self):
        with self.assertRaises(engine.EngineError):
            engine.SimpleEngine.popen_uci("koi-definitely-missing-engine.exe")
        with self.assertRaises(engine.EngineError):
            engine.SimpleEngine.popen_uci([])
        with self.assertRaises(engine.EngineError):
            engine.SimpleEngine.popen_uci("")

    def test_popen_uci_accepts_bytes_command_and_rejects_newline_injection(self):
        environment = dict(os.environ)
        environment["FAKE_SCENARIO"] = "cp"
        with engine.SimpleEngine.popen_uci(
            [os.fsencode(sys.executable), os.fsencode(str(self.script_path)), os.fsencode(str(self.log_path))],
            env=environment,
        ) as session:
            with self.assertRaises(engine.EngineError):
                session.configure({"Hash\nquit": 16})
            with self.assertRaises(engine.EngineError):
                session.configure({"DebugFile": "a\rb"})
            info = session.analyse(chess.Board(), engine.Limit(depth=1))
            self.assertEqual(info["depth"], 3)

    def test_terminated_engine_raises_terminated_error(self):
        session = self.spawn("terminate")
        with self.assertRaises(engine.EngineTerminatedError):
            session.analyse(chess.Board(), engine.Limit(depth=1))

    def test_closed_engine_rejects_commands(self):
        session = self.spawn()
        session.quit()
        with self.assertRaises(engine.EngineError):
            session.analyse(chess.Board(), engine.Limit(depth=1))

    def test_configure_chatter_respects_cumulative_timeout(self):
        session = self.spawn("chatter_ready")
        started = time.monotonic()
        with self.assertRaises(engine.EngineError):
            session.configure({"Hash": 32}, timeout=0.15)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.5)

    def test_analyse_and_play_timeout_on_stalled_search(self):
        session = self.spawn("stall_go")
        with self.assertRaises(engine.EngineError):
            session.analyse(chess.Board(), engine.Limit(depth=2), timeout=0.15)
        with self.assertRaises(engine.EngineError):
            session.play(chess.Board(), engine.Limit(depth=2), timeout=0.15)

    def test_configure_and_analyse_multipv_are_serialized(self):
        session = self.spawn("slow_multipv")
        errors = []

        def run_analyse():
            try:
                session.analyse(chess.Board(), engine.Limit(depth=2), multipv=3)
            except Exception as exc:  # pragma: no cover - surfaced in assertion
                errors.append(exc)

        def run_configure():
            try:
                time.sleep(0.01)
                session.configure({"Hash": 32})
            except Exception as exc:  # pragma: no cover - surfaced in assertion
                errors.append(exc)

        t1 = threading.Thread(target=run_analyse)
        t2 = threading.Thread(target=run_configure)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertFalse(errors, f"unexpected worker errors: {errors}")

        commands = self.commands()
        multipv_index = commands.index("setoption name MultiPV value 3")
        self.assertEqual(commands[multipv_index + 1], "isready")
        self.assertTrue(commands[multipv_index + 2].startswith("position fen "))
        self.assertEqual(commands[multipv_index + 3], "go depth 2")

    def test_quit_closes_stdin_when_quit_command_is_ignored(self):
        session = self.spawn("ignore_quit")
        started = time.monotonic()
        session.quit()
        self.assertLess(time.monotonic() - started, 2.0)

    def test_analyse_preserves_score_and_pv_across_trailing_currmove_and_info_string(self):
        session = self.spawn("trailing_info")
        info = session.analyse(chess.Board(), engine.Limit(depth=3))
        self.assertEqual(info["depth"], 3)
        self.assertEqual(info["score"].pov(chess.WHITE).score(), 42)
        self.assertEqual([move.uci() for move in info["pv"]], ["e2e4", "e7e5"])

    def test_legal_moves_chatter_respects_cumulative_timeout(self):
        session = self.spawn("chatter_perft")
        started = time.monotonic()
        with self.assertRaises(engine.EngineError):
            session.legal_moves(chess.Board(), timeout=0.15)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.5)

    def test_malformed_info_tokens_do_not_crash_analyse(self):
        session = self.spawn("malformed_info")
        info = session.analyse(chess.Board(), engine.Limit(depth=4))
        self.assertEqual(info["depth"], 4)
        self.assertEqual(info["nodes"], 321)
        self.assertEqual(info["score"].pov(chess.WHITE).score(), 17)
        self.assertEqual([move.uci() for move in info["pv"]], ["g1f3"])

    def test_nonfinite_timeouts_are_rejected(self):
        session = self.spawn()
        for bad_timeout in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(timeout=bad_timeout):
                with self.assertRaises(engine.EngineError):
                    engine.SimpleEngine.popen_uci(
                        [sys.executable, str(self.script_path)],
                        timeout=bad_timeout,
                    )
                with self.assertRaises(engine.EngineError):
                    session.configure({"Hash": 16}, timeout=bad_timeout)
                with self.assertRaises(engine.EngineError):
                    session.analyse(chess.Board(), engine.Limit(depth=1), timeout=bad_timeout)
                with self.assertRaises(engine.EngineError):
                    session.play(chess.Board(), engine.Limit(depth=1), timeout=bad_timeout)
                with self.assertRaises(engine.EngineError):
                    session.legal_moves(chess.Board(), timeout=bad_timeout)

    def test_unthrottled_stdout_flood_respects_deadline(self):
        session = self.spawn("flood_go")
        started = time.monotonic()
        with self.assertRaises(engine.EngineError):
            session.analyse(chess.Board(), engine.Limit(depth=2), timeout=0.15)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.5)

    def test_analyse_parses_uci_fields_after_pv_such_as_tbhits(self):
        session = self.spawn("pv_with_tbhits")
        info = session.analyse(chess.Board(), engine.Limit(depth=6))
        self.assertEqual(info["depth"], 6)
        self.assertEqual(info["seldepth"], 8)
        self.assertEqual(info["nodes"], 5000)
        self.assertEqual(info["tbhits"], 4)
        self.assertTrue(info.get("lowerbound"))
        self.assertEqual(info["score"].pov(chess.WHITE).score(), 150)
        self.assertEqual([move.uci() for move in info["pv"]], ["e2e4", "e7e5"])

        parsed = engine._parse_info_line(
            "info depth 5 score cp 25 upperbound pv d2d4 d7d5 tbhits 2 string tb probe".split()
        )
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual([move.uci() for move in parsed["pv"]], ["d2d4", "d7d5"])
        self.assertEqual(parsed["tbhits"], 2)
        self.assertTrue(parsed["upperbound"])
        self.assertEqual(parsed["string"], "tb probe")


if __name__ == "__main__":
    unittest.main()
