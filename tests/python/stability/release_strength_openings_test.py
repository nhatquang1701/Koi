"""The strength opening sample is fixed before any release match is played."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(ROOT / "tools" / "stability"))
sys.path.insert(0, str(ROOT / "tools" / "measurement"))

import koi_chess as chess  # noqa: E402
from sample_release_openings import sample_openings  # noqa: E402


class ReleaseStrengthOpeningsTest(unittest.TestCase):
    def test_iid_sample_is_deterministic_legal_and_has_160_named_draws(self):
        curated = ROOT / "tests" / "data" / "openings" / "openings-curated-32.txt"
        first = sample_openings(curated, sample_count=160, seed=20260926)
        second = sample_openings(curated, sample_count=160, seed=20260926)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 160)
        self.assertEqual(len({name for name, _ in first}), 160)
        roots = set()
        sample_numbers = set()
        for name, moves in first:
            root, _, sample = name.rpartition("-sample-")
            self.assertIn(int(sample), range(1, 161))
            sample_numbers.add(int(sample))
            roots.add(root)
            board = chess.Board()
            for text in moves:
                move = chess.Move.from_uci(text)
                self.assertTrue(board.is_legal(move), f"{name}: {text}")
                board.push(move)
        self.assertGreaterEqual(len(roots), 25)
        self.assertEqual(sample_numbers, set(range(1, 161)))

    def test_cli_validation_exits_two_with_stderr_diagnostic(self):
        script = ROOT / "tools" / "stability" / "sample_release_openings.py"
        curated = ROOT / "tests" / "data" / "openings" / "openings-curated-32.txt"
        with tempfile.TemporaryDirectory() as tmp:
            output_path = pathlib.Path(tmp) / "sampled.txt"
            bad_count = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--curated",
                    str(curated),
                    "--sample-count",
                    "0",
                    "--seed",
                    "1",
                    "--output",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(bad_count.returncode, 2, bad_count.stdout)
            self.assertIn("sample_release_openings: error:", bad_count.stderr)

            missing_curated = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--curated",
                    str(pathlib.Path(tmp) / "missing.txt"),
                    "--sample-count",
                    "1",
                    "--seed",
                    "1",
                    "--output",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(missing_curated.returncode, 2, missing_curated.stdout)
            self.assertIn("sample_release_openings: error:", missing_curated.stderr)

    def test_cli_writes_deterministic_formatted_output_and_rejects_malformed_curated_files(self):
        script = ROOT / "tools" / "stability" / "sample_release_openings.py"
        curated = ROOT / "tests" / "data" / "openings" / "openings-curated-32.txt"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            out_a = tmp_path / "nested" / "sample-a.txt"
            out_b = tmp_path / "nested" / "sample-b.txt"
            for out_file in (out_a, out_b):
                res = subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--curated",
                        str(curated),
                        "--sample-count",
                        "12",
                        "--seed",
                        "99",
                        "--output",
                        str(out_file),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("wrote 12 sampled openings", res.stdout)
            text_a = out_a.read_text(encoding="utf-8")
            self.assertEqual(text_a, out_b.read_text(encoding="utf-8"))
            lines = text_a.splitlines()
            self.assertTrue(lines[0].startswith("# ") and "seed=99; sample_count=12" in lines[0])
            self.assertEqual(len(lines), 13)

            bad_cases = [
                ("no_sep.txt", "missing-separator e2e4\n", "one separator"),
                ("dup.txt", "same | e2e4\nsame | d2d4\n", "missing or duplicate name"),
                ("illegal.txt", "bad | e2e5\n", "illegal move"),
                ("terminal.txt", "fools | f2f3 e7e5 g2g4 d8h4\n", "no legal continuation"),
                ("empty.txt", "# comment only\n\n", "no entries"),
            ]
            for filename, content, expected_msg in bad_cases:
                bad_file = tmp_path / filename
                bad_file.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, expected_msg):
                    sample_openings(bad_file, sample_count=2, seed=1)

            in_place_curated = tmp_path / "curated-copy.txt"
            original_curated = "italian | e2e4 e7e5 g1f3 b8c6 f1c4\n"
            in_place_curated.write_text(original_curated, encoding="utf-8")
            in_place = subprocess.run(
                [
                    sys.executable, str(script),
                    "--curated", str(in_place_curated),
                    "--sample-count", "2", "--seed", "1",
                    "--output", str(in_place_curated),
                ],
                capture_output=True, text=True, encoding="utf-8", timeout=15, check=False,
            )
            self.assertEqual(in_place.returncode, 2)
            self.assertIn("must not overwrite curated file", in_place.stderr)
            self.assertEqual(in_place_curated.read_text(encoding="utf-8"), original_curated)

            out_dir = tmp_path / "out-dir"
            out_dir.mkdir()
            dir_out = subprocess.run(
                [
                    sys.executable, str(script),
                    "--curated", str(in_place_curated),
                    "--sample-count", "2", "--seed", "1",
                    "--output", str(out_dir),
                ],
                capture_output=True, text=True, encoding="utf-8", timeout=15, check=False,
            )
            self.assertEqual(dir_out.returncode, 2)
            self.assertIn("output path is a directory", dir_out.stderr)

            dir_in = subprocess.run(
                [
                    sys.executable, str(script),
                    "--curated", str(out_dir),
                    "--sample-count", "2", "--seed", "1",
                    "--output", str(tmp_path / "out.txt"),
                ],
                capture_output=True, text=True, encoding="utf-8", timeout=15, check=False,
            )
            self.assertEqual(dir_in.returncode, 2)
            self.assertIn("is not a file", dir_in.stderr)


if __name__ == "__main__":
    unittest.main()
