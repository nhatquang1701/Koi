"""Regression tests for the Bullet-to-Koi corpus perspective conversion.

The Bullet text format stores White-relative scores; Koi's trainer and engine
treat a corpus score as side-to-move relative.  The v5 official corpus was
built without the conversion, so every Black-to-move row trained a
sign-inverted target and the network's evaluations became unusable.  These
tests pin the conversion contract used by
``tools/measurement/convert_bullet_corpus.py``.
"""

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

from convert_bullet_corpus import convert_file, convert_line  # noqa: E402
import validate_corpus_perspective  # noqa: E402

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


class BulletConversionTests(unittest.TestCase):
    def test_white_to_move_score_is_unchanged(self) -> None:
        row = f"{STARTPOS} w KQkq - 0 1 | 42 | 0.5"
        self.assertEqual(convert_line(row), f"{STARTPOS} w KQkq - 0 1;42")

    def test_black_to_move_score_is_negated(self) -> None:
        row = f"{STARTPOS} b KQkq - 0 1 | 42 | 0.5"
        self.assertEqual(convert_line(row), f"{STARTPOS} b KQkq - 0 1;-42")

    def test_mirrored_pair_converts_to_the_same_side_to_move_score(self) -> None:
        # A position and its colour mirror describe the same evaluation from
        # the mover's point of view: Bullet stores +55 for White to move and
        # -55 for the mirrored Black-to-move board, and both must convert to
        # +55 after the side-to-move flip.  The mirror FEN is spelled out
        # because koi_chess has no Board.mirror().
        white_fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3"
        mirror_fen = "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 0 3"
        self.assertEqual(chess.Board(white_fen).turn, chess.WHITE)
        self.assertEqual(chess.Board(mirror_fen).turn, chess.BLACK)
        white_row = f"{white_fen} | 55 | 0.5"
        mirror_row = f"{mirror_fen} | -55 | 0.5"
        self.assertEqual(convert_line(white_row).split(";")[1], "55")
        self.assertEqual(convert_line(mirror_row).split(";")[1], "55")

    def test_blank_and_malformed_rows_are_skipped(self) -> None:
        self.assertIsNone(convert_line(""))
        self.assertIsNone(convert_line("   "))
        self.assertIsNone(convert_line("not a bullet row"))
        self.assertIsNone(convert_line("not a fen | 42 | 0.5"))
        self.assertIsNone(convert_line(f"{STARTPOS} w KQkq - 0 1 | nope | 0.5"))
        self.assertIsNone(convert_line(f"{STARTPOS} w KQkq - 0 1 | inf | 0.5"))
        self.assertIsNone(convert_line(f"{STARTPOS} w KQkq - 0 1 | nan | 0.5"))

    def test_cli_missing_input_exits_two(self) -> None:
        script = REPO_ROOT / "tools" / "measurement" / "convert_bullet_corpus.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            nested_out = root / "uncreated" / "out.txt"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--input",
                    str(root / "missing.txt"),
                    "--output",
                    str(nested_out),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, proc.stdout)
            self.assertIn("convert_bullet_corpus: error:", proc.stderr)
            self.assertFalse(
                nested_out.parent.exists(),
                "missing input must fail before creating output parent directories",
            )

            # Same input/output path must refuse in-place truncation and preserve content.
            corpus = root / "same.txt"
            original = f"{STARTPOS} w KQkq - 0 1 | 42 | 0.5\n"
            corpus.write_text(original, encoding="utf-8")
            same_proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--input",
                    str(corpus),
                    "--output",
                    str(corpus),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(same_proc.returncode, 2, same_proc.stdout)
            self.assertIn("must differ", same_proc.stderr)
            self.assertEqual(corpus.read_text(encoding="utf-8"), original)

            # Directory input or output must fail cleanly with exit 2.
            dir_proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--input",
                    str(root),
                    "--output",
                    str(root / "out.txt"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(dir_proc.returncode, 2, dir_proc.stdout)
            self.assertIn("not a regular file", dir_proc.stderr)

            # Case-alias input/output on case-insensitive filesystems (e.g. Windows)
            # must not truncate in place.
            if sys.platform == "win32":
                upper_alias = root / "SAME.TXT"
                alias_proc = subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--input",
                        str(corpus),
                        "--output",
                        str(upper_alias),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                    check=False,
                )
                self.assertEqual(alias_proc.returncode, 2, alias_proc.stdout)
                self.assertIn("must differ", alias_proc.stderr)
                self.assertEqual(corpus.read_text(encoding="utf-8"), original)

    def test_convert_file_writes_side_to_move_scores(self) -> None:
        rows = [
            f"{STARTPOS} w KQkq - 0 1 | 10 | 1.0",
            f"{STARTPOS} b KQkq - 0 1 | 10 | 1.0",
            "",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "source.txt"
            destination = pathlib.Path(tmp) / "corpus.txt"
            source.write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
            written = convert_file(source, destination, progress_every=0)
            self.assertEqual(written, 2)
            self.assertEqual(
                destination.read_text(encoding="utf-8").splitlines(),
                [f"{STARTPOS} w KQkq - 0 1;10", f"{STARTPOS} b KQkq - 0 1;-10"],
            )

    def test_material_stm_and_pearson_edge_cases(self) -> None:
        # White up a queen (+900 for White, -900 when Black to move).
        white_up_q_w = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        white_up_q_b = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
        self.assertEqual(validate_corpus_perspective.material_stm(white_up_q_w), 900)
        self.assertEqual(validate_corpus_perspective.material_stm(white_up_q_b), -900)

        self.assertAlmostEqual(validate_corpus_perspective.pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0)
        self.assertAlmostEqual(validate_corpus_perspective.pearson([1.0, 2.0, 3.0], [-2.0, -4.0, -6.0]), -1.0)
        # Zero variance on either axis returns 0.0 without ZeroDivisionError.
        self.assertEqual(validate_corpus_perspective.pearson([5.0, 5.0], [1.0, 2.0]), 0.0)
        self.assertEqual(validate_corpus_perspective.pearson([1.0, 2.0], [3.0, 3.0]), 0.0)

    def test_perspective_validator_handles_valid_inverted_empty_and_cli_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            valid_corpus = root / "valid.txt"
            valid_rows = [
                "# header comment",
                "malformed-no-semicolon",
                "bad fen;100",
                f"{STARTPOS} w KQkq - 0 1;not-an-int",
                # White up a queen (+900 stm material) -> positive cp
                "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1;900",
                # Black to move and down a queen (-900 stm material) -> negative cp
                "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1;-900",
                # Black up a rook (+500 stm material) -> positive cp
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR b KQkq - 0 1;500",
                # White down a rook (-500 stm material) -> negative cp
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w KQkq - 0 1;-500",
            ]
            valid_corpus.write_text("\n".join(valid_rows) + "\n", encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                # Invalid CLI arguments -> exit 2.
                self.assertEqual(
                    validate_corpus_perspective.main([str(valid_corpus), "--threshold", "nan"]),
                    2,
                )
                self.assertEqual(
                    validate_corpus_perspective.main([str(valid_corpus), "--threshold", "1.5"]),
                    2,
                )
                self.assertEqual(
                    validate_corpus_perspective.main([str(valid_corpus), "--threshold", "-1.5"]),
                    2,
                )
                self.assertEqual(
                    validate_corpus_perspective.main([str(valid_corpus), "--sample", "0"]),
                    2,
                )
                self.assertEqual(
                    validate_corpus_perspective.main([str(root / "missing.txt")]),
                    2,
                )
                # Valid STM corpus passes even with reservoir subsampling.
                self.assertEqual(
                    validate_corpus_perspective.main([str(valid_corpus), "--sample", "3", "--threshold", "0.8"]),
                    0,
                )

            # Empty / comment-only corpus -> exit 3 ("no usable rows").
            empty_corpus = root / "empty.txt"
            empty_corpus.write_text("# only comments\nmalformed\n", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(validate_corpus_perspective.main([str(empty_corpus)]), 3)
            self.assertIn("no usable rows", err.getvalue())

            # Sign-inverted (White-relative) corpus fails with exit 1.
            inverted_corpus = root / "inverted.txt"
            inverted_corpus.write_text(
                "\n".join(
                    [
                        # Black to move down a queen, but white-relative +900 instead of -900!
                        "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1;900",
                        # Black to move up a rook, but white-relative -500 instead of +500!
                        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR b KQkq - 0 1;-500",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(
                    validate_corpus_perspective.main([str(inverted_corpus), "--threshold", "0.8"]),
                    1,
                )
            self.assertIn("FAIL:", err.getvalue())

    def test_end_to_end_bullet_conversion_passes_perspective_validation(self) -> None:
        # Bullet rows store White-relative scores; convert_file must flip Black-to-move rows
        # so the resulting corpus passes validate_corpus_perspective.
        bullet_rows = [
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 900 | 1.0",
            "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1 | 900 | 1.0",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR b KQkq - 0 1 | -500 | 0.0",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w KQkq - 0 1 | -500 | 0.0",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src = root / "bullet.txt"
            dst = root / "koi.txt"
            src.write_text("\n".join(bullet_rows) + "\n", encoding="utf-8")
            self.assertEqual(convert_file(src, dst, progress_every=0), 4)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    validate_corpus_perspective.main([str(dst), "--threshold", "0.95"]),
                    0,
                )


if __name__ == "__main__":
    unittest.main()
