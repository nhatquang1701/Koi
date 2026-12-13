from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(ROOT / "tools" / "measurement"))
import koi_chess as chess  # noqa: E402
import gen_training_data  # noqa: E402


class GenTrainingDataTest(unittest.TestCase):
    def test_parser_defaults_match_documented_values(self):
        args = gen_training_data.build_parser().parse_args(["label"])
        self.assertEqual(args.game_depth, 4)
        self.assertEqual(args.label_depth, 9)
        self.assertEqual(args.games, 2000)
        self.assertEqual(args.label_hash, 64)
        self.assertAlmostEqual(args.noise_fraction, 0.15)
        self.assertFalse(args.resume)

    def test_resume_seeds_dedup_from_existing_positions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "positions.txt"
            fens = [
                "4k3/8/8/8/8/8/P7/4K3 w - - 0 1",
                "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            ]
            path.write_text("\n".join(fens) + "\n\n", encoding="utf-8")
            seen = gen_training_data.load_seen_positions(path)
            expected = {gen_training_data.position_key(chess.Board(fen)) for fen in fens}
            self.assertEqual(seen, expected)
            self.assertEqual(
                gen_training_data.load_seen_positions(Path(temporary) / "missing.txt"), set()
            )

    def test_label_resume_reader_parses_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "labels.txt"
            path.write_text(
                "4k3/8/8/8/8/8/P7/4K3 w - - 0 1;12;e2e4\n"
                "\n"
                "4k3/8/8/8/8/8/8/4K3 b - - 0 1;-8;e8e7;0.5\n",
                encoding="utf-8",
            )
            self.assertEqual(
                gen_training_data.load_labeled_fens(path),
                {"4k3/8/8/8/8/8/P7/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/4K3 b - - 0 1"},
            )
            self.assertEqual(
                gen_training_data.load_labeled_fens(Path(temporary) / "missing.txt"), set()
            )

    def test_game_result_tokens_are_white_relative(self):
        self.assertEqual(
            gen_training_data.game_result(chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")),
            "1.0",
        )
        self.assertEqual(
            gen_training_data.game_result(chess.Board("7K/6q1/6k1/8/8/8/8/8 w - - 0 1")),
            "0.0",
        )
        self.assertEqual(
            gen_training_data.game_result(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")),
            "0.5",
        )

    def test_resume_reader_accepts_result_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "positions.txt"
            fens = [
                "4k3/8/8/8/8/8/P7/4K3 w - - 0 1",
                "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            ]
            path.write_text(f"{fens[0]};1.0\n{fens[1]};0.5\n", encoding="utf-8")
            seen = gen_training_data.load_seen_positions(path)
            expected = {gen_training_data.position_key(chess.Board(fen)) for fen in fens}
            self.assertEqual(seen, expected)

    def test_consumers_ignore_the_optional_result_column(self):
        import koi_dataset

        row = koi_dataset.parse_row(b"4k3/8/8/8/8/8/P7/4K3 w - - 0 1;12;e2e4;1.0")
        self.assertIsNotNone(row)
        board, cp = row
        self.assertEqual(cp, 12)
        self.assertEqual(board.fen(), "4k3/8/8/8/8/8/P7/4K3 w - - 0 1")

    def test_move_weight_prefers_captures_checks_and_promotions(self):
        quiet = chess.Board()
        self.assertEqual(gen_training_data.move_weight(quiet, chess.Move.from_uci("e2e4")), 1)

        check = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
        self.assertEqual(gen_training_data.move_weight(check, chess.Move.from_uci("h1h8")), 3)

        capture = chess.Board("4k3/8/8/8/8/8/1p6/1R2K3 w - - 0 1")
        self.assertEqual(gen_training_data.move_weight(capture, chess.Move.from_uci("b1b2")), 4)

        promotion = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        self.assertEqual(gen_training_data.move_weight(promotion, chess.Move.from_uci("a7a8n")), 5)

        capture_promotion = chess.Board("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        self.assertEqual(
            gen_training_data.move_weight(capture_promotion, chess.Move.from_uci("a7b8n")), 8
        )

    def test_main_rejects_invalid_numeric_bounds(self):
        cases = (
            ["all", "--workers", "0"],
            ["all", "--games", "0"],
            ["all", "--game-depth", "0"],
            ["all", "--label-depth", "0"],
            ["all", "--game-hash", "0"],
            ["all", "--label-hash", "0"],
            ["all", "--noise-fraction", "1.5"],
            ["all", "--limit", "-1"],
        )
        for argv in cases:
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as ctx:
                gen_training_data.main(argv)
            self.assertEqual(ctx.exception.code, 2)

    def test_label_handles_missing_score_without_key_error(self):
        class _DummyEngine:
            def analyse(self, _board, _limit):
                return {"pv": []}

        labeler = object.__new__(gen_training_data.Labeler)
        labeler.engine = _DummyEngine()
        labeler.limit = chess.engine.Limit(depth=1)
        self.assertIsNone(labeler.label(chess.Board()))

    def test_run_label_stage_returns_error_on_missing_positions_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = gen_training_data.build_parser().parse_args(
                [
                    "label",
                    "--positions",
                    str(Path(temporary) / "does-not-exist.txt"),
                    "--output",
                    str(Path(temporary) / "labels.txt"),
                ]
            )
            self.assertEqual(gen_training_data.run_label_stage(args), 2)

    def test_run_label_stage_restarts_after_transient_crash_and_fails_on_repeated_crashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            positions = Path(temporary) / "positions.txt"
            output = Path(temporary) / "labels.txt"
            fens = [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
            ]
            positions.write_text("\n".join(f"{fen};0.5" for fen in fens) + "\n", encoding="utf-8")

            # Transient crash on first call, healthy after restart.
            calls = {"count": 0, "inits": 0}

            class _TransientCrashLabeler:
                def __init__(self, *_a, **_kw):
                    calls["inits"] += 1

                def label(self, _board):
                    calls["count"] += 1
                    if calls["count"] == 1:
                        raise chess.engine.EngineTerminatedError("transient crash")
                    return (15, "e2e4")

                def close(self):
                    pass

            original = gen_training_data.Labeler
            try:
                gen_training_data.Labeler = _TransientCrashLabeler
                args = gen_training_data.build_parser().parse_args(
                    [
                        "label",
                        "--positions",
                        str(positions),
                        "--output",
                        str(output),
                        "--workers",
                        "1",
                    ]
                )
                self.assertEqual(gen_training_data.run_label_stage(args), 0)
                self.assertEqual(calls["inits"], 2)
                lines = [ln for ln in output.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines), 3)

                # Repeated crashes fail cleanly with exit code 1 instead of silently succeeding.
                class _AlwaysCrashLabeler:
                    def __init__(self, *_a, **_kw):
                        pass

                    def label(self, _board):
                        raise chess.engine.EngineTerminatedError("persistent crash")

                    def close(self):
                        pass

                gen_training_data.Labeler = _AlwaysCrashLabeler
                output_fail = Path(temporary) / "labels_fail.txt"
                args_fail = gen_training_data.build_parser().parse_args(
                    [
                        "label",
                        "--positions",
                        str(positions),
                        "--output",
                        str(output_fail),
                        "--workers",
                        "1",
                    ]
                )
                self.assertEqual(gen_training_data.run_label_stage(args_fail), 1)
            finally:
                gen_training_data.Labeler = original

    def test_play_games_discards_aborted_game_and_fails_on_repeated_crashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            positions = Path(temporary) / "positions.txt"
            state = {"calls": 0, "inits": 0}

            class _AbortOnceLabeler:
                def __init__(self, *_a, **_kw):
                    state["inits"] += 1

                def best_move(self, board, _depth):
                    state["calls"] += 1
                    if state["calls"] == 8:
                        raise chess.engine.EngineTerminatedError("mid-game crash")
                    return next(iter(board.legal_moves))

                def close(self):
                    pass

            original = gen_training_data.Labeler
            try:
                gen_training_data.Labeler = _AbortOnceLabeler
                args = gen_training_data.build_parser().parse_args(
                    [
                        "games",
                        "--positions",
                        str(positions),
                        "--games",
                        "1",
                        "--workers",
                        "1",
                        "--noise-fraction",
                        "0",
                        "--seed",
                        "1",
                    ]
                )
                self.assertEqual(gen_training_data.run_games_stage(args), 0)
                self.assertEqual(state["inits"], 2)
                self.assertEqual(positions.read_text(encoding="utf-8").strip(), "")

                class _AlwaysCrashGameLabeler:
                    def __init__(self, *_a, **_kw):
                        pass

                    def best_move(self, _board, _depth):
                        raise chess.engine.EngineTerminatedError("persistent crash")

                    def close(self):
                        pass

                gen_training_data.Labeler = _AlwaysCrashGameLabeler
                args_fail = gen_training_data.build_parser().parse_args(
                    [
                        "games",
                        "--positions",
                        str(positions),
                        "--games",
                        "4",
                        "--workers",
                        "1",
                        "--noise-fraction",
                        "0",
                        "--seed",
                        "1",
                    ]
                )
                self.assertEqual(gen_training_data.run_games_stage(args_fail), 1)
            finally:
                gen_training_data.Labeler = original

    def test_run_label_stage_stops_early_when_limit_reached(self):
        with tempfile.TemporaryDirectory() as temporary:
            positions = Path(temporary) / "positions.txt"
            output = Path(temporary) / "labels.txt"
            fens = [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
                "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            ]
            positions.write_text("\n".join(f"{fen};0.5" for fen in fens) + "\n", encoding="utf-8")

            calls = {"count": 0}

            class _CountingLabeler:
                def __init__(self, *_a, **_kw):
                    pass

                def label(self, _board):
                    calls["count"] += 1
                    return (10, "e2e4")

                def close(self):
                    pass

            original = gen_training_data.Labeler
            try:
                gen_training_data.Labeler = _CountingLabeler
                args = gen_training_data.build_parser().parse_args(
                    [
                        "label",
                        "--positions",
                        str(positions),
                        "--output",
                        str(output),
                        "--workers",
                        "1",
                        "--limit",
                        "2",
                    ]
                )
                self.assertEqual(gen_training_data.run_label_stage(args), 0)
                self.assertEqual(calls["count"], 2)
                lines = [ln for ln in output.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines), 2)
            finally:
                gen_training_data.Labeler = original

    def test_labeler_closes_engine_if_configure_fails(self):
        closed = {"quit": False}

        class _FailingEngine:
            def configure(self, _options):
                raise RuntimeError("bad option")

            def quit(self):
                closed["quit"] = True

        original_popen = chess.engine.SimpleEngine.popen_uci
        try:
            chess.engine.SimpleEngine.popen_uci = classmethod(lambda cls, _path: _FailingEngine())
            with self.assertRaisesRegex(RuntimeError, "bad option"):
                gen_training_data.Labeler(Path("fake-sf"), depth=1, hash_mb=16)
        finally:
            chess.engine.SimpleEngine.popen_uci = original_popen
        self.assertTrue(closed["quit"])

    def test_run_label_stage_enforces_exact_limit_across_multiple_workers(self):
        import threading

        with tempfile.TemporaryDirectory() as temporary:
            positions = Path(temporary) / "positions.txt"
            output = Path(temporary) / "labels.txt"
            fens = [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
                "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
            ]
            positions.write_text("\n".join(f"{fen};0.5" for fen in fens) + "\n", encoding="utf-8")

            barrier = threading.Barrier(4, timeout=5.0)
            arrived = {"done": False}
            arrive_lock = threading.Lock()

            class _ConcurrentLabeler:
                def __init__(self, *_a, **_kw):
                    pass

                def label(self, _board):
                    with arrive_lock:
                        should_wait = not arrived["done"]
                    if should_wait:
                        try:
                            barrier.wait()
                        except threading.BrokenBarrierError:
                            pass
                        with arrive_lock:
                            arrived["done"] = True
                    return (10, "e2e4")

                def close(self):
                    pass

            original = gen_training_data.Labeler
            try:
                gen_training_data.Labeler = _ConcurrentLabeler
                args = gen_training_data.build_parser().parse_args(
                    [
                        "label",
                        "--positions",
                        str(positions),
                        "--output",
                        str(output),
                        "--workers",
                        "4",
                        "--limit",
                        "2",
                    ]
                )
                self.assertEqual(gen_training_data.run_label_stage(args), 0)
                lines = [ln for ln in output.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines), 2)
            finally:
                gen_training_data.Labeler = original

    def test_play_games_excludes_terminal_positions(self):
        with tempfile.TemporaryDirectory() as temporary:
            positions = Path(temporary) / "positions.txt"
            terminal_reached = {"count": 0}

            class _TerminalMoveLabeler:
                def __init__(self, *_a, **_kw):
                    pass

                def best_move(self, board, _depth):
                    for move in board.legal_moves:
                        board.push(move)
                        is_over = board.is_game_over(claim_draw=False)
                        board.pop()
                        if is_over:
                            terminal_reached["count"] += 1
                            return move
                    # Prefer reversing the last move's piece back to force a
                    # quick fivefold repetition (or mate) cleanly inside MAX_PLIES.
                    if board.move_stack:
                        last_to = board.move_stack[-1].to_square
                        for move in board.legal_moves:
                            if move.from_square == last_to:
                                return move
                    return next(iter(board.legal_moves))

                def close(self):
                    pass

            original_labeler = gen_training_data.Labeler
            original_min_plies = gen_training_data.MIN_PLIES
            try:
                gen_training_data.Labeler = _TerminalMoveLabeler
                gen_training_data.MIN_PLIES = 1
                args = gen_training_data.build_parser().parse_args(
                    [
                        "games",
                        "--positions",
                        str(positions),
                        "--games",
                        "3",
                        "--workers",
                        "1",
                        "--noise-fraction",
                        "0",
                        "--seed",
                        "7",
                    ]
                )
                self.assertEqual(gen_training_data.run_games_stage(args), 0)
            finally:
                gen_training_data.Labeler = original_labeler
                gen_training_data.MIN_PLIES = original_min_plies

            self.assertGreater(terminal_reached["count"], 0)
            written = [ln for ln in positions.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreater(len(written), 0)
            for row in written:
                fen = row.split(";", 1)[0]
                self.assertFalse(
                    chess.Board(fen).is_game_over(claim_draw=False),
                    f"play_games must not write terminal position: {row}",
                )

    def test_main_rejects_directory_stockfish_same_paths_and_nan_noise(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp_dir = Path(temporary)
            fake_sf = temp_dir / "fake_stockfish.exe"
            fake_sf.write_bytes(b"")
            positions = temp_dir / "positions.txt"
            positions.write_text("4k3/8/8/8/8/8/P7/4K3 w - - 0 1;0.5\n", encoding="utf-8")

            # Directory passed as --stockfish must fail cleanly with code 2.
            self.assertEqual(
                gen_training_data.main(
                    [
                        "games",
                        "--stockfish",
                        str(temp_dir),
                        "--positions",
                        str(positions),
                    ]
                ),
                2,
            )

            # Same --positions and --output path must fail before modifying data.
            for stage in ("label", "all"):
                with self.subTest(stage=stage):
                    self.assertEqual(
                        gen_training_data.main(
                            [
                                stage,
                                "--stockfish",
                                str(fake_sf),
                                "--positions",
                                str(positions),
                                "--output",
                                str(positions),
                            ]
                        ),
                        2,
                    )
            self.assertEqual(
                positions.read_text(encoding="utf-8"),
                "4k3/8/8/8/8/8/P7/4K3 w - - 0 1;0.5\n",
            )

            # NaN noise-fraction rejected by argument parser.
            with self.assertRaises(SystemExit) as ctx:
                gen_training_data.main(["all", "--noise-fraction", "nan"])
            self.assertEqual(ctx.exception.code, 2)

            # Never allow --positions or --output to overwrite --stockfish in place.
            sf_before = fake_sf.read_bytes()
            with contextlib.redirect_stderr(io.StringIO()) as err_pos:
                self.assertEqual(
                    gen_training_data.main(
                        ["games", "--stockfish", str(fake_sf), "--positions", str(fake_sf)]
                    ),
                    2,
                )
            self.assertIn("must not overwrite --stockfish", err_pos.getvalue())
            with contextlib.redirect_stderr(io.StringIO()) as err_out:
                self.assertEqual(
                    gen_training_data.main(
                        [
                            "label",
                            "--stockfish",
                            str(fake_sf),
                            "--positions",
                            str(positions),
                            "--output",
                            str(fake_sf),
                        ]
                    ),
                    2,
                )
            self.assertIn("must not overwrite --stockfish", err_out.getvalue())
            self.assertEqual(fake_sf.read_bytes(), sf_before)

    def test_stage_guards_reject_directories_same_path_and_invalid_parents(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp_dir = Path(temporary)
            sub_dir = temp_dir / "existing_dir"
            sub_dir.mkdir()
            positions = temp_dir / "positions.txt"
            positions.write_text("4k3/8/8/8/8/8/P7/4K3 w - - 0 1;0.5\n", encoding="utf-8")
            blocker = temp_dir / "blocker_file"
            blocker.write_text("x", encoding="utf-8")

            games_dir_args = gen_training_data.build_parser().parse_args(
                ["games", "--positions", str(sub_dir)]
            )
            self.assertEqual(gen_training_data.run_games_stage(games_dir_args), 2)

            games_bad_parent_args = gen_training_data.build_parser().parse_args(
                ["games", "--positions", str(blocker / "positions.txt")]
            )
            self.assertEqual(gen_training_data.run_games_stage(games_bad_parent_args), 2)

            label_dir_args = gen_training_data.build_parser().parse_args(
                ["label", "--positions", str(positions), "--output", str(sub_dir)]
            )
            self.assertEqual(gen_training_data.run_label_stage(label_dir_args), 2)

            label_same_args = gen_training_data.build_parser().parse_args(
                ["label", "--positions", str(positions), "--output", str(positions)]
            )
            self.assertEqual(gen_training_data.run_label_stage(label_same_args), 2)

            label_bad_parent_args = gen_training_data.build_parser().parse_args(
                ["label", "--positions", str(positions), "--output", str(blocker / "labels.txt")]
            )
            self.assertEqual(gen_training_data.run_label_stage(label_bad_parent_args), 2)

    def test_run_label_stage_skips_spawning_engines_when_all_positions_resumed(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp_dir = Path(temporary)
            fen = "4k3/8/8/8/8/8/P7/4K3 w - - 0 1"
            positions = temp_dir / "positions.txt"
            output = temp_dir / "labels.txt"
            positions.write_text(f"{fen};0.5\n", encoding="utf-8")
            output.write_text(f"{fen};15;e1d1;0.5\n", encoding="utf-8")

            spawned = {"count": 0}

            class _MustNotSpawnLabeler:
                def __init__(self, *_a, **_kw):
                    spawned["count"] += 1
                    raise AssertionError("Labeler should not spawn when pending == 0")

            original = gen_training_data.Labeler
            try:
                gen_training_data.Labeler = _MustNotSpawnLabeler
                args = gen_training_data.build_parser().parse_args(
                    [
                        "label",
                        "--positions",
                        str(positions),
                        "--output",
                        str(output),
                        "--workers",
                        "2",
                        "--resume",
                    ]
                )
                self.assertEqual(gen_training_data.run_label_stage(args), 0)
            finally:
                gen_training_data.Labeler = original
            self.assertEqual(spawned["count"], 0)


if __name__ == "__main__":
    unittest.main()
