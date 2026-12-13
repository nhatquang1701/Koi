"""Unit tests for the Stockfish-verified Polyglot book builder."""

from __future__ import annotations

import io
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[3]
for extra in (ROOT / "tools" / "book", ROOT / "tools" / "measurement"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import build_verified_book as builder
import koi_chess as chess
import polyglot


class VerifiedBookBuilderTest(unittest.TestCase):
    def test_polyglot_keys_match_engine_reference_vectors(self):
        start = chess.Board()
        self.assertEqual(polyglot.polyglot_key(start), 0x463B96181691FC9C)

        start.push(chess.Move.from_uci("e2e4"))
        self.assertEqual(polyglot.polyglot_key(start), 0x823C9B50FD114196)

        castling = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertEqual(polyglot.polyglot_key(castling), 0xFDA239CC692A6053)
        self.assertEqual(
            polyglot.encode_move(castling, chess.Move.from_uci("e1g1")),
            (chess.parse_square("h1")) | (chess.parse_square("e1") << 6),
        )
        self.assertEqual(
            polyglot.encode_move(castling, chess.Move.from_uci("e1c1")),
            (chess.parse_square("a1")) | (chess.parse_square("e1") << 6),
        )

        ep_yes = chess.Board("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2")
        ep_no = chess.Board("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2")
        self.assertEqual(polyglot.polyglot_key(ep_yes), 0x849991DFA8617835)
        self.assertEqual(polyglot.polyglot_key(ep_no), 0x4BA8D401A2BC3ABC)

        promo = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        self.assertEqual(polyglot.polyglot_key(promo), 0xE7783B5A70DA7685)
        self.assertEqual(
            polyglot.encode_move(promo, chess.Move.from_uci("a7a8q")),
            chess.parse_square("a8") | (chess.parse_square("a7") << 6) | (4 << 12),
        )

    def test_minimax_prunes_popular_human_trap_and_handles_cycles(self):
        pgn_text = "\n".join(
            [
                '[Event "T"]\n[WhiteElo "2200"]\n[BlackElo "2200"]\n[TimeControl "300+0"]\n[Result "1-0"]\n\n1. e4 e5 2. Qh5 Nc6 *\n',
            ]
            * 10
            + [
                '[Event "T"]\n[WhiteElo "2200"]\n[BlackElo "2200"]\n[TimeControl "300+0"]\n[Result "1-0"]\n\n1. e4 e5 2. Qh5 Nc6 1-0\n',
            ]
            * 12
            + [
                '[Event "T"]\n[WhiteElo "2200"]\n[BlackElo "2200"]\n[TimeControl "300+0"]\n[Result "1/2-1/2"]\n\n1. e4 e5 2. Nf3 Nc6 1/2-1/2\n',
            ]
            * 4
            + [
                '[Event "T"]\n[WhiteElo "2200"]\n[BlackElo "2200"]\n[TimeControl "300+0"]\n[Result "1/2-1/2"]\n\n1. Nf3 Nf6 2. Ng1 Ng8 1/2-1/2\n',
            ]
            * 5
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            pgn_path = tmp / "sample.pgn"
            pgn_path.write_text(pgn_text, encoding="utf-8")

            dag = builder.extract_candidate_tree(
                sources=[str(pgn_path)],
                seed_openings=[],
                min_elo=2000.0,
                min_opponent=1800,
                min_base_seconds=180,
                max_ply=8,
                min_count=2,
                max_nodes=100,
            )

            # Key lookup for tested positions
            b = chess.Board()
            k_start = polyglot.polyglot_key(b)
            b.push(chess.Move.from_uci("e2e4"))
            k_e4 = polyglot.polyglot_key(b)
            b.push(chess.Move.from_uci("e7e5"))
            k_e4e5 = polyglot.polyglot_key(b)

            b_trap = b.copy(stack=False)
            b_trap.push(chess.Move.from_uci("d1h5"))
            k_qh5 = polyglot.polyglot_key(b_trap)

            b_sound = b.copy(stack=False)
            b_sound.push(chess.Move.from_uci("g1f3"))
            k_nf3 = polyglot.polyglot_key(b_sound)

            # Static eval: Qh5 fails sharply (Black up +95 cp after d1h5); Nf3 is normal (-20 cp for Black -> +20 White)
            evals = {k: builder.EngineEval(eval_cp=0) for k in dag.fens}
            evals[k_start] = builder.EngineEval(eval_cp=25)
            evals[k_e4] = builder.EngineEval(eval_cp=-20)
            evals[k_e4e5] = builder.EngineEval(eval_cp=20)
            evals[k_qh5] = builder.EngineEval(eval_cp=95)
            evals[k_nf3] = builder.EngineEval(eval_cp=-20)

            records = builder.minimax_and_prune(
                dag, evals, tolerance_cp=25, min_abs_cp=-65, max_size_bytes=4096
            )
            e4e5_entries = [r for r in records if r[0] == k_e4e5]
            self.assertEqual(len(e4e5_entries), 1, "Dubious 2.Qh5 trap (-95 cp) must be pruned")
            self.assertEqual(
                e4e5_entries[0][1],
                polyglot.encode_move(chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"), chess.Move.from_uci("g1f3")),
            )

            # Write and verify sorting & record alignment
            out_bin = tmp / "out.bin"
            data = polyglot.write_book(out_bin, records)
            self.assertEqual(len(data) % 16, 0)
            unpacked = [struct.unpack_from(">QHHI", data, off) for off in range(0, len(data), 16)]
            keys = [row[0] for row in unpacked]
            self.assertEqual(keys, sorted(keys))

    def test_budget_pruner_respects_max_size_bytes_and_reachability(self):
        start = chess.Board()
        pgn_lines = []
        for idx, open_mv in enumerate(["e4", "d4", "c4", "Nf3"]):
            for reply in ["e5", "c5", "d5", "Nf6"]:
                b = start.copy(stack=False)
                m1 = b.parse_san(open_mv)
                b.push(m1)
                try:
                    b.parse_san(reply)
                except ValueError:
                    continue
                pgn_lines.append(
                    f'[Event "E{idx}"]\n[WhiteElo "2300"]\n[BlackElo "2300"]\n[TimeControl "300+0"]\n[Result "1/2-1/2"]\n\n1. {open_mv} {reply} 2. Nc3 Nc6 1/2-1/2\n\n' * 4
                )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            pgn = tmp / "wide.pgn"
            pgn.write_text("".join(pgn_lines), encoding="utf-8")
            dag = builder.extract_candidate_tree(
                sources=[str(pgn)],
                seed_openings=[],
                min_elo=2000.0,
                min_opponent=1800,
                min_base_seconds=180,
                max_ply=4,
                min_count=2,
                max_nodes=100,
            )
            evals = {k: builder.EngineEval(eval_cp=0) for k in dag.fens}
            records = builder.minimax_and_prune(
                dag, evals, tolerance_cp=30, min_abs_cp=-65, max_size_bytes=128
            )
            self.assertGreater(len(records), 0)
            self.assertLessEqual(len(records) * 16, 128)

    def test_scored_info_parser_ignores_trailing_strings_and_caps_bounds(self):
        self.assertIsNone(builder._parse_scored_info("info string NNUE evaluation using foo"))
        self.assertIsNone(builder._parse_scored_info("info string score cp 45 upperbound pv e2e4"))
        self.assertIsNone(builder._parse_scored_info("info depth 14 currmove e2e4 currmovenumber 1"))
        self.assertEqual(
            builder._parse_scored_info("info depth 14 seldepth 20 multipv 1 score cp 28 nodes 50000 pv e2e4 e7e5"),
            (28, "e2e4", False),
        )
        self.assertEqual(
            builder._parse_scored_info("info depth 15 score cp 120 upperbound pv d2d4"),
            (120, "d2d4", True),
        )
        self.assertEqual(
            builder._parse_scored_info("info depth 15 score cp 30 string lowerbound score cp -999"),
            (30, None, False),
        )

    def test_seed_openings_loads_eco_tsv_and_uci_lines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            tsv = tmp / "openings.tsv"
            tsv.write_text(
                "eco\tname\tpgn\nB90\tSicilian Najdorf\t1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6\n",
                encoding="utf-8",
            )
            uci_file = tmp / "uci.txt"
            uci_file.write_text("# comment\nd2d4 g8f6 c2c4 e7e6\n", encoding="utf-8")

            dag = builder.extract_candidate_tree(
                sources=[],
                seed_openings=[str(tsv), str(uci_file)],
                min_elo=2000.0,
                min_opponent=1800,
                min_base_seconds=180,
                max_ply=12,
                min_count=1,
                max_nodes=100,
            )
            start = chess.Board()
            root_edges = dag.edges[polyglot.polyglot_key(start)]
            self.assertIn("e2e4", root_edges)
            self.assertIn("d2d4", root_edges)
            self.assertTrue(root_edges["e2e4"].sf_seeded)

    def test_zstd_cli_fallback_handles_early_close_and_reports_errors(self):
        class FakeZstdProc:
            def __init__(self, stdout_text: str, stderr_text: str, returncode: int):
                self.stdout = io.StringIO(stdout_text)
                self.stderr = io.StringIO(stderr_text)
                self.returncode = None
                self._final_rc = returncode
                self.terminated = False

            def poll(self):
                return self.returncode

            def terminate(self):
                self.terminated = True
                self.returncode = -15

            def kill(self):
                self.returncode = -9

            def wait(self, timeout=None):
                if self.returncode is None:
                    self.returncode = self._final_rc
                return self.returncode

        early_proc = FakeZstdProc("line1\nline2\nline3\n", "", returncode=141)
        with mock.patch.object(builder, "zstandard", None), mock.patch.object(
            builder.subprocess, "Popen", return_value=early_proc
        ):
            gen = builder._open_pgn_lines(pathlib.Path("sample.pgn.zst"))
            self.assertEqual(next(gen), "line1\n")
            gen.close()
        self.assertTrue(early_proc.terminated)
        self.assertTrue(early_proc.stdout.closed)
        self.assertTrue(early_proc.stderr.closed)

        failing_proc = FakeZstdProc("partial\n", "corrupt frame\n", returncode=1)
        with mock.patch.object(builder, "zstandard", None), mock.patch.object(
            builder.subprocess, "Popen", return_value=failing_proc
        ):
            with self.assertRaisesRegex(RuntimeError, "corrupt frame"):
                list(builder._open_pgn_lines(pathlib.Path("corrupt.pgn.zst")))
        self.assertTrue(failing_proc.stdout.closed)
        self.assertTrue(failing_proc.stderr.closed)

    def test_eval_worker_chunk_raises_when_engine_exits_before_bestmove(self):
        class CrashingEngineProc:
            def __init__(self):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("uciok\nreadyok\ninfo depth 1 score cp 15\n")
                self.stderr = None
                self.returncode = 1

            def poll(self):
                return self.returncode

            def kill(self):
                pass

            def wait(self, timeout=None):
                return self.returncode

        with mock.patch.object(
            builder.subprocess, "Popen", return_value=CrashingEngineProc()
        ) as popen_mock:
            with self.assertRaisesRegex(RuntimeError, "before bestmove"):
                builder._eval_worker_chunk(
                    ("fake-engine", [(1, chess.Board().fen())], 1000, 0, 16)
                )
        self.assertEqual(popen_mock.call_args.kwargs["stderr"], builder.subprocess.DEVNULL)

    def test_eval_worker_chunk_keeps_results_when_quit_times_out(self):
        class SlowQuitEngineProc:
            def __init__(self):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO(
                    "uciok\nreadyok\ninfo depth 8 score cp 42 pv e2e4\nbestmove e2e4\n"
                )
                self.stderr = None
                self.returncode = None
                self.killed = False

            def poll(self):
                return self.returncode

            def kill(self):
                self.killed = True
                self.returncode = -9

            def wait(self, timeout=None):
                if not self.killed and timeout is not None:
                    raise builder.subprocess.TimeoutExpired("fake-engine", timeout)
                return self.returncode

        proc = SlowQuitEngineProc()
        with mock.patch.object(builder.subprocess, "Popen", return_value=proc):
            out = builder._eval_worker_chunk(
                ("fake-engine", [(123, chess.Board().fen())], 1000, 0, 16)
            )
        self.assertEqual(out, [(123, 42, "e2e4")])
        self.assertTrue(proc.killed)

    def test_extract_candidate_tree_survives_extra_and_missing_blank_lines(self):
        pgn_text = (
            "\n\n"
            '[Event "SkippedLow"]\n[WhiteElo "1500"]\n[BlackElo "1500"]\n'
            '[TimeControl "300+0"]\n[Result "1-0"]\n\n\n'
            "1. a4 a5 1-0\n\n\n"
            '[Event "Qual1"]\n[WhiteElo "2300"]\n[BlackElo "2300"]\n'
            '[TimeControl "300+0"]\n[Result "1-0"]\n\n\n'
            "1. e4 e5 2. Nf3 Nc6 1-0\n"
            '[Event "Qual2BackToBack"]\n[WhiteElo "2300"]\n[BlackElo "2300"]\n'
            '[TimeControl "300+0"]\n[Result "0-1"]\n\n'
            "1. e4 e5 2. Nf3 Nc6 0-1\n\n\n"
            '[Event "Qual3NoBlankAfterHeaders"]\n[WhiteElo "2300"]\n[BlackElo "2300"]\n'
            '[TimeControl "300+0"]\n[Result "1/2-1/2"]\n'
            "1. d4 d5 1/2-1/2\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            pgn_path = pathlib.Path(tmpdir) / "spacing.pgn"
            pgn_path.write_text(pgn_text, encoding="utf-8")
            dag = builder.extract_candidate_tree(
                sources=[str(pgn_path)],
                seed_openings=[],
                min_elo=2000.0,
                min_opponent=1800,
                min_base_seconds=180,
                max_ply=6,
                min_count=1,
                max_nodes=100,
            )
            root_edges = dag.edges.get(dag.root_key, {})
            self.assertNotIn("a2a4", root_edges)
            self.assertIn("e2e4", root_edges)
            self.assertEqual(root_edges["e2e4"].count, 2)
            # Only one d2d4 game, which is below ply<=4 threshold (2), so confirm it ran
            # by checking via a second game with d4.

        pgn_two_d4 = pgn_text + (
            '[Event "Qual4NoBlankAfterHeaders"]\n[WhiteElo "2300"]\n[BlackElo "2300"]\n'
            '[TimeControl "300+0"]\n[Result "1/2-1/2"]\n'
            "1. d4 d5 1/2-1/2\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            pgn_path = pathlib.Path(tmpdir) / "spacing2.pgn"
            pgn_path.write_text(pgn_two_d4, encoding="utf-8")
            dag = builder.extract_candidate_tree(
                sources=[str(pgn_path)],
                seed_openings=[],
                min_elo=2000.0,
                min_opponent=1800,
                min_base_seconds=180,
                max_ply=6,
                min_count=1,
                max_nodes=100,
            )
            root_edges = dag.edges.get(dag.root_key, {})
            self.assertEqual(root_edges["e2e4"].count, 2)
            self.assertEqual(root_edges["d2d4"].count, 2)

    def test_header_qualification_base_seconds_and_mate_info_parsing(self):
        self.assertEqual(builder._parse_base_seconds(""), 0)
        self.assertEqual(builder._parse_base_seconds("-"), 0)
        self.assertEqual(builder._parse_base_seconds("bad"), 0)
        self.assertEqual(builder._parse_base_seconds("300+2"), 300)
        self.assertEqual(builder._parse_base_seconds("40/1800"), 1800)
        self.assertEqual(builder._parse_base_seconds("40/1800+30"), 1800)

        base_headers = {
            "Result": "1-0",
            "WhiteElo": "2200",
            "BlackElo": "2100",
            "TimeControl": "300+0",
            "Variant": "Standard",
        }
        self.assertEqual(builder.qualify_headers(base_headers, 2000.0, 1800, 180), 2)
        self.assertEqual(builder.qualify_headers({**base_headers, "Result": "1/2-1/2"}, 2000.0, 1800, 180), 1)
        self.assertEqual(builder.qualify_headers({**base_headers, "Result": "0-1"}, 2000.0, 1800, 180), 0)
        for bad_override in (
            {"Result": "*"},
            {"WhiteElo": "1750"},
            {"WhiteElo": "1900", "BlackElo": "1950"},
            {"WhiteElo": "?"},
            {"TimeControl": "60+0"},
            {"TimeControl": "-"},
            {"Variant": "Chess960"},
        ):
            with self.subTest(bad_override=bad_override):
                self.assertIsNone(builder.qualify_headers({**base_headers, **bad_override}, 2000.0, 1800, 180))

        self.assertEqual(
            builder._parse_scored_info("info depth 10 score mate 3 pv e2e4 e7e5"),
            (9997, "e2e4", False),
        )
        self.assertEqual(
            builder._parse_scored_info("info depth 10 score mate -2 lowerbound pv 0000"),
            (-9998, None, True),
        )
        self.assertIsNone(builder._parse_scored_info("info depth 10 score cp notanint pv e2e4"))

    def test_cli_validation_rejects_bad_paths_overwrite_and_bounds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            seed = tmp / "seed.txt"
            seed.write_text("e2e4 e7e5\n", encoding="utf-8")
            fake_engine = tmp / "engine.bin"
            fake_engine.write_bytes(b"stub")
            out_dir = tmp / "out_dir"
            out_dir.mkdir()
            cache = tmp / "cache.jsonl"
            cache.write_text("", encoding="utf-8")

            cases = [
                (["--engine", str(fake_engine), "--output", str(tmp / "book.bin")], "pass --source"),
                (["--seed-openings", str(seed), "--engine", str(tmp / "missing.exe"), "--output", str(tmp / "book.bin")], "executable not found"),
                (["--seed-openings", str(seed), "--engine", str(out_dir), "--output", str(tmp / "book.bin")], "not a file"),
                (["--seed-openings", str(seed), "--engine", str(fake_engine), "--output", str(out_dir)], "is a directory"),
                (["--seed-openings", str(seed), "--engine", str(fake_engine), "--output", str(seed)], "must not overwrite input"),
                (["--seed-openings", str(seed), "--engine", str(fake_engine), "--cache-jsonl", str(cache), "--output", str(cache)], "must not overwrite --cache-jsonl"),
                (["--seed-openings", str(seed), "--engine", str(fake_engine), "--output", str(tmp / "book.bin"), "--workers", "0"], "--workers"),
                (["--seed-openings", str(seed), "--engine", str(fake_engine), "--output", str(tmp / "book.bin"), "--nodes", "0", "--depth", "0"], "--nodes"),
                (["--seed-openings", str(seed), "--engine", str(fake_engine), "--output", str(tmp / "book.bin"), "--max-size-bytes", "8"], "--max-size-bytes"),
            ]
            for argv, expected in cases:
                with self.subTest(argv=argv):
                    buf = io.StringIO()
                    with mock.patch.object(sys, "stderr", buf):
                        rc = builder.main(argv)
                    self.assertEqual(rc, 2)
                    self.assertIn(expected, buf.getvalue())
            self.assertEqual(seed.read_text(encoding="utf-8"), "e2e4 e7e5\n")


if __name__ == "__main__":
    unittest.main()
