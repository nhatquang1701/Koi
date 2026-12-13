"""Unit tests for tools/measurement/validate_corpus_perspective.py."""

from __future__ import annotations

import contextlib
import io
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(REPO_ROOT / "tools" / "measurement"))

import koi_chess as chess  # noqa: E402
import validate_corpus_perspective as validator  # noqa: E402

SCRIPT = REPO_ROOT / "tools" / "measurement" / "validate_corpus_perspective.py"


class ValidateCorpusPerspectiveTests(unittest.TestCase):
    def test_material_stm_respects_side_to_move_and_piece_values(self) -> None:
        white_up_queen = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        black_down_queen = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
        kings_only = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
        black_up_minor = chess.Board("4k3/8/8/8/8/8/8/4K2b b - - 0 1")

        self.assertEqual(validator.material_stm(white_up_queen), 900)
        self.assertEqual(validator.material_stm(black_down_queen), -900)
        self.assertEqual(validator.material_stm(kings_only), 0)
        self.assertEqual(validator.material_stm(black_up_minor), 330)

    def test_pearson_handles_perfect_inverted_and_constant_series(self) -> None:
        self.assertAlmostEqual(validator.pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0, places=9)
        self.assertAlmostEqual(validator.pearson([1.0, 2.0, 3.0], [-2.0, -4.0, -6.0]), -1.0, places=9)
        self.assertEqual(validator.pearson([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]), 0.0)
        self.assertEqual(validator.pearson([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]), 0.0)
        self.assertEqual(validator.pearson([], []), 0.0)
        self.assertEqual(validator.pearson([1.0], [1.0, 2.0]), 0.0)

    def test_accepts_stm_corpus_and_ignores_comments_and_malformed_lines(self) -> None:
        rows = [
            "# header comment",
            "",
            "bad-line-without-semicolon",
            "not-a-valid-fen;100",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1;not-an-int",
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1;900;e2e4",
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1;-900;e7e5",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR b KQkq - 0 1;500;e7e5",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w KQkq - 0 1;-500;e2e4",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = pathlib.Path(tmp) / "stm.txt"
            corpus.write_text("\n".join(rows) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), str(corpus), "--sample", "10", "--threshold", "0.95"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("rows 4 sampled 4", proc.stdout)
            self.assertIn("PASS: corpus scores look side-to-move relative", proc.stdout)

    def test_rejects_white_relative_black_to_move_corpus_with_exit_one(self) -> None:
        # Simulate the classic sign-inversion bug: Black-to-move rows keep White-relative signs.
        rows = [
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1;900",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR b KQkq - 0 1;-500",
            "4k3/8/8/8/8/8/4P3/4K3 b - - 0 1;120",
            "4k3/4p3/8/8/8/8/8/4K3 b - - 0 1;-120",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = pathlib.Path(tmp) / "inverted.txt"
            corpus.write_text("\n".join(rows) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), str(corpus), "--threshold", "0.8"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 1, proc.stdout)
            self.assertIn("FAIL: side-to-move correlation", proc.stderr)

    def test_reservoir_sampling_caps_sample_size_deterministically(self) -> None:
        base_rows = [
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1;900",
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1;-900",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR b KQkq - 0 1;500",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w KQkq - 0 1;-500",
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1;110",
            "4k3/4p3/8/8/8/8/8/4K3 b - - 0 1;110",
        ]
        rows = base_rows * 4
        with tempfile.TemporaryDirectory() as tmp:
            corpus = pathlib.Path(tmp) / "large.txt"
            corpus.write_text("\n".join(rows) + "\n", encoding="utf-8")
            stdout_a = io.StringIO()
            stderr_a = io.StringIO()
            with contextlib.redirect_stdout(stdout_a), contextlib.redirect_stderr(stderr_a):
                rc_a = validator.main([str(corpus), "--sample", "10", "--seed", "12345", "--threshold", "0.9"])
            stdout_b = io.StringIO()
            stderr_b = io.StringIO()
            with contextlib.redirect_stdout(stdout_b), contextlib.redirect_stderr(stderr_b):
                rc_b = validator.main([str(corpus), "--sample", "10", "--seed", "12345", "--threshold", "0.9"])
            self.assertEqual(rc_a, 0, stderr_a.getvalue())
            self.assertEqual(rc_b, 0, stderr_b.getvalue())
            self.assertEqual(stdout_a.getvalue(), stdout_b.getvalue())
            self.assertIn("rows 24 sampled 10", stdout_a.getvalue())
            self.assertIn("PASS: corpus scores look side-to-move relative", stdout_a.getvalue())

    def test_argument_validation_missing_file_and_empty_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            missing = tmp_path / "missing.txt"
            empty = tmp_path / "empty.txt"
            empty.write_text("# only comments\n\nmalformed\n", encoding="utf-8")

            for argv, expected_rc in (
                ([str(missing)], 2),
                ([str(tmp_path)], 2),
                ([str(empty), "--sample", "0"], 2),
                ([str(empty), "--threshold", "1.5"], 2),
                ([str(empty), "--threshold", "-1.5"], 2),
                ([str(empty), "--threshold", "inf"], 2),
                ([str(empty), "--threshold", "nan"], 2),
                ([str(empty)], 3),
            ):
                stdout = io.StringIO()
                stderr = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    rc = validator.main(argv)
                self.assertEqual(rc, expected_rc, f"argv={argv}")
                self.assertTrue(stderr.getvalue().strip(), f"expected diagnostic for argv={argv}")

            proc = subprocess.run(
                [sys.executable, str(SCRIPT), str(tmp_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("not a regular file", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)

    def test_utf8_bom_corpus_retains_first_row(self) -> None:
        rows = [
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1;900",
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1;-900",
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1;100",
            "4k3/4p3/8/8/8/8/8/4K3 b - - 0 1;100",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = pathlib.Path(tmp) / "bom.txt"
            corpus.write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = validator.main([str(corpus), "--threshold", "0.9"])
            self.assertEqual(rc, 0, stderr.getvalue())
            self.assertIn("rows 4 sampled 4", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
