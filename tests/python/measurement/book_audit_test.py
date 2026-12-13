"""Unit tests for tools/measurement/book_audit.py CLI wrapper."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(REPO_ROOT / "tools" / "measurement"))

import book_audit  # noqa: E402
import elo_oracle  # noqa: E402

SCRIPT = REPO_ROOT / "tools" / "measurement" / "book_audit.py"


class BookAuditCliTests(unittest.TestCase):
    def test_forwards_arguments_and_enables_book_audit_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pgn = root / "games.pgn"
            koi = root / "koi"
            sf = root / "stockfish"
            book = root / "book.bin"
            out = root / "report.json"
            net = root / "koi.nnue"

            with mock.patch.object(elo_oracle, "main", return_value=0) as fake_main:
                rc = book_audit.main(
                    [
                        "--pgn",
                        str(pgn),
                        "--koi",
                        str(koi),
                        "--stockfish",
                        str(sf),
                        "--book",
                        str(book),
                        "--output",
                        str(out),
                        "--movetime-ms",
                        "250",
                        "--threads",
                        "4",
                        "--koi-eval-file",
                        str(net),
                    ]
                )

            self.assertEqual(rc, 0)
            fake_main.assert_called_once()
            forwarded = fake_main.call_args.args[0]
            self.assertIn("--book-audit", forwarded)
            self.assertIn("--koi-eval-file", forwarded)
            self.assertIn(str(net), forwarded)
            self.assertNotIn("--hce", forwarded)
            self.assertEqual(forwarded[forwarded.index("--movetime-ms") + 1], "250")
            self.assertEqual(forwarded[forwarded.index("--threads") + 1], "4")

    def test_default_output_path_and_hce_forwarding(self) -> None:
        default_out = pathlib.Path("artifacts/verification/book-audit-test.json")
        with (
            mock.patch.object(elo_oracle, "default_report_path", return_value=default_out) as fake_default,
            mock.patch.object(elo_oracle, "main", return_value=0) as fake_main,
        ):
            rc = book_audit.main(
                [
                    "--pgn",
                    "games.pgn",
                    "--koi",
                    "koi",
                    "--stockfish",
                    "sf",
                    "--book",
                    "book.bin",
                    "--hce",
                ]
            )
        self.assertEqual(rc, 0)
        fake_default.assert_called_once_with("book-audit")
        forwarded = fake_main.call_args.args[0]
        self.assertIn("--hce", forwarded)
        self.assertEqual(forwarded[forwarded.index("--output") + 1], str(default_out))

    def test_rejects_conflicting_evaluator_flags_and_invalid_oracle_parameters(self) -> None:
        parser = book_audit._build_parser()
        base = ["--pgn", "g.pgn", "--koi", "koi", "--stockfish", "sf", "--book", "b.bin"]

        with self.assertRaises(SystemExit) as conflict:
            parser.parse_args(base + ["--hce", "--koi-eval-file", "net.nnue"])
        self.assertEqual(conflict.exception.code, 2)

        with self.assertRaises(SystemExit) as bad_threads:
            parser.parse_args(base + ["--threads", "2"])
        self.assertEqual(bad_threads.exception.code, 2)

        with self.assertRaises(SystemExit) as bad_time:
            parser.parse_args(base + ["--movetime-ms", "0"])
        self.assertEqual(bad_time.exception.code, 2)

    def test_subprocess_reports_clean_error_without_traceback_on_missing_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--pgn",
                    str(root / "missing.pgn"),
                    "--koi",
                    str(root / "missing-koi"),
                    "--stockfish",
                    str(root / "missing-sf"),
                    "--book",
                    str(root / "missing.bin"),
                    "--output",
                    str(root / "out.json"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("book_audit: error:", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    unittest.main()
