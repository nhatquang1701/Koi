"""Unit tests for tools/measurement/validate_corpus_perspective.py."""

from __future__ import annotations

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

    def test_argument_validation_missing_file_and_empty_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            missing = tmp_path / "missing.txt"
            empty = tmp_path / "empty.txt"
            empty.write_text("# only comments\n\nmalformed\n", encoding="utf-8")

            self.assertEqual(validator.main([str(missing)]), 2)
            self.assertEqual(validator.main([str(empty), "--sample", "0"]), 2)
            self.assertEqual(validator.main([str(empty), "--threshold", "1.5"]), 2)
            self.assertEqual(validator.main([str(empty), "--threshold", "-1.5"]), 2)
            self.assertEqual(validator.main([str(empty), "--threshold", "inf"]), 2)
            self.assertEqual(validator.main([str(empty)]), 3)


if __name__ == "__main__":
    unittest.main()
