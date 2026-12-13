from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import sys
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests" / "support"))
import unittest_progress  # noqa: E402,F401

from tools.measurement import book_audit, stockfish_match


class StockfishMatchOptionsTests(unittest.TestCase):
    def setUp(self):
        self.parser = stockfish_match._build_parser()
        self.base = ["--koi", r"C:\Koi\koi.exe", "--stockfish", r"C:\Stockfish\stockfish.exe"]

    def test_defaults_use_documented_measurement_settings(self):
        command = stockfish_match.build_command(self.parser.parse_args(self.base), powershell="pwsh-test")
        self.assertEqual(command[command.index("-Hash") + 1], "512")
        self.assertEqual(command[command.index("-KoiBookRandom") + 1], "false")
        self.assertNotIn("-OpponentElo", command)

    def test_book_random_and_explicit_opponent_elo_are_forwarded_and_clamped(self):
        args = self.parser.parse_args(self.base + ["--book-random", "true", "--opponent-elo", "0"])
        command = stockfish_match.build_command(args, powershell="pwsh-test")
        self.assertEqual(command[command.index("-KoiBookRandom") + 1], "true")
        self.assertEqual(command[command.index("-OpponentElo") + 1], "1320")

    def test_explicit_opponent_elo_is_forwarded(self):
        args = self.parser.parse_args(self.base + ["--opponent-elo", "2100"])
        command = stockfish_match.build_command(args, powershell="pwsh-test")
        self.assertEqual(command[command.index("-OpponentElo") + 1], "2100")

    def test_invalid_book_random_and_opponent_elo_are_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_args(self.base + ["--book-random", "maybe"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_args(self.base + ["--opponent-elo", "not-an-elo"])

    def test_operator_documentation_covers_strength_aliases_clamping_and_omission(self):
        documentation = (Path(__file__).resolve().parents[3] / "tools" / "README.md").read_text(encoding="utf-8")
        self.assertIn("`--opponent-elo`", documentation)
        self.assertIn("`--stockfish-elo`", documentation)
        self.assertIn("`-OpponentElo`", documentation)
        self.assertIn("`-StockfishElo`", documentation)
        self.assertIn("1320..3190", documentation)
        self.assertRegex(documentation, r"(?is)omit.*strength limiting.*disabled")

    def test_paired_run_metadata_is_forwarded_to_the_uci_harness(self):
        args = self.parser.parse_args(
            self.base + ["--batch-id", "batch-03", "--run-label", "before"]
        )
        command = stockfish_match.build_command(args, powershell="pwsh-test")
        self.assertEqual(command[command.index("-BatchId") + 1], "batch-03")
        self.assertEqual(command[command.index("-RunLabel") + 1], "before")

    def test_evaluator_flags_and_paired_colors_are_forwarded_and_validated(self):
        default_cmd = stockfish_match.build_command(
            self.parser.parse_args(self.base), powershell="pwsh-test"
        )
        self.assertNotIn("-KoiEvalFile", default_cmd)
        self.assertNotIn("-KoiEvaluatorMode", default_cmd)
        self.assertNotIn("-PairedColors", default_cmd)

        args = self.parser.parse_args(
            self.base
            + [
                "--koi-eval-file",
                "artifacts/networks/koi.nnue",
                "--koi-evaluator-mode",
                "nnue-v9",
                "--paired-colors",
            ]
        )
        command = stockfish_match.build_command(args, powershell="pwsh-test")
        self.assertEqual(
            command[command.index("-KoiEvalFile") + 1],
            str(Path("artifacts/networks/koi.nnue")),
        )
        self.assertEqual(command[command.index("-KoiEvaluatorMode") + 1], "nnue-v9")
        self.assertIn("-PairedColors", command)

        args_v10 = self.parser.parse_args(
            self.base
            + [
                "--koi-eval-file",
                "artifacts/networks/koi-v10.nnue",
                "--koi-evaluator-mode",
                "nnue-v10",
            ]
        )
        command_v10 = stockfish_match.build_command(args_v10, powershell="pwsh-test")
        self.assertEqual(command_v10[command_v10.index("-KoiEvaluatorMode") + 1], "nnue-v10")

        args_v11 = self.parser.parse_args(
            self.base
            + [
                "--koi-eval-file",
                "artifacts/networks/koi-v11.nnue",
                "--koi-evaluator-mode",
                "nnue-v11",
            ]
        )
        command_v11 = stockfish_match.build_command(args_v11, powershell="pwsh-test")
        self.assertEqual(command_v11[command_v11.index("-KoiEvaluatorMode") + 1], "nnue-v11")

        for mode in ("nnue-v12", "nnue-v13", "nnue-v14"):
            args_mode = self.parser.parse_args(
                self.base
                + [
                    "--koi-eval-file",
                    f"artifacts/networks/koi-{mode}.nnue",
                    "--koi-evaluator-mode",
                    mode,
                ]
            )
            command_mode = stockfish_match.build_command(args_mode, powershell="pwsh-test")
            self.assertEqual(command_mode[command_mode.index("-KoiEvaluatorMode") + 1], mode)

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_args(self.base + ["--koi-evaluator-mode", "nnue-v99"])

    def test_book_depth_rejects_negative_values_and_book_audit_rejects_conflicting_evaluator_flags(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_args(self.base + ["--book-depth", "-1"])

        args_zero = self.parser.parse_args(self.base + ["--book-depth", "0"])
        command_zero = stockfish_match.build_command(args_zero, powershell="pwsh-test")
        self.assertEqual(command_zero[command_zero.index("-KoiBookDepth") + 1], "0")

        audit_parser = book_audit._build_parser()
        audit_base = [
            "--pgn",
            "games.pgn",
            "--koi",
            r"C:\Koi\koi.exe",
            "--stockfish",
            r"C:\Stockfish\stockfish.exe",
            "--book",
            "book.bin",
        ]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            audit_parser.parse_args(audit_base + ["--koi-eval-file", "net.nnue", "--hce"])

    def test_time_control_limits_mutual_exclusion_and_position_files(self):
        tc_args = self.parser.parse_args(
            self.base
            + [
                "--time-control",
                "5+3",
                "--fen-file",
                "fens.txt",
                "--replay-path",
                "koi-replay.exe",
                "--koi-color",
                "black",
                "--own-book",
                "true",
                "--max-plies",
                "200",
                "--timeout-ms",
                "12000",
                "--stockfish-elo",
                "5000",
            ]
        )
        tc_cmd = stockfish_match.build_command(tc_args, powershell="pwsh-test")
        self.assertEqual(tc_cmd[tc_cmd.index("-TimeControl") + 1], "5+3")
        self.assertNotIn("-Depth", tc_cmd)
        self.assertNotIn("-MovetimeMs", tc_cmd)
        self.assertNotIn("-Nodes", tc_cmd)
        self.assertEqual(tc_cmd[tc_cmd.index("-FenFile") + 1], "fens.txt")
        self.assertEqual(tc_cmd[tc_cmd.index("-ReplayPath") + 1], "koi-replay.exe")
        self.assertEqual(tc_cmd[tc_cmd.index("-KoiColor") + 1], "black")
        self.assertEqual(tc_cmd[tc_cmd.index("-KoiOwnBook") + 1], "true")
        self.assertEqual(tc_cmd[tc_cmd.index("-MaxPlies") + 1], "200")
        self.assertEqual(tc_cmd[tc_cmd.index("-TimeoutMilliseconds") + 1], "12000")
        self.assertEqual(tc_cmd[tc_cmd.index("-OpponentElo") + 1], "3190")

        nodes_args = self.parser.parse_args(
            self.base + ["--nodes", "25000", "--opening-file", "openings.txt"]
        )
        nodes_cmd = stockfish_match.build_command(nodes_args, powershell="pwsh-test")
        self.assertEqual(nodes_cmd[nodes_cmd.index("-Nodes") + 1], "25000")
        self.assertEqual(nodes_cmd[nodes_cmd.index("-OpeningFile") + 1], "openings.txt")
        self.assertNotIn("-Depth", nodes_cmd)

        for bad_flags in (
            ["--time-control", "0+5"],
            ["--time-control", "5"],
            ["--time-control", "5+3", "--movetime-ms", "100"],
            ["--movetime-ms", "100", "--nodes", "5000"],
            ["--fen-file", "a.txt", "--opening-file", "b.txt"],
            ["--movetime-ms", "0"],
            ["--threads", "0"],
            ["--hash", "0"],
        ):
            with self.subTest(bad_flags=bad_flags):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.parser.parse_args(self.base + bad_flags)

    def test_find_powershell_preference_and_main_warning_and_error_paths(self):
        with mock.patch.object(stockfish_match.shutil, "which", side_effect=[None, "/usr/bin/powershell"]):
            self.assertEqual(stockfish_match._find_powershell(), "/usr/bin/powershell")
        with mock.patch.object(stockfish_match.shutil, "which", return_value=None):
            with self.assertRaises(stockfish_match.MatchToolError):
                stockfish_match._find_powershell()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            koi = root / "koi.exe"
            sf = root / "stockfish.exe"
            koi.write_bytes(b"koi")
            sf.write_bytes(b"sf")
            real_base = ["--koi", str(koi), "--stockfish", str(sf), "--output-directory", str(root / "out")]

            completed = mock.Mock(returncode=0)
            stderr_default = io.StringIO()
            with (
                mock.patch.object(stockfish_match, "build_command", return_value=["pwsh", "-File", "x.ps1"]),
                mock.patch.object(stockfish_match.subprocess, "run", return_value=completed),
                contextlib.redirect_stderr(stderr_default),
            ):
                rc = stockfish_match.main(real_base)
            self.assertEqual(rc, 0)
            self.assertIn("--depth 4", stderr_default.getvalue())

            stderr_timed = io.StringIO()
            with (
                mock.patch.object(stockfish_match, "build_command", return_value=["pwsh", "-File", "x.ps1"]),
                mock.patch.object(stockfish_match.subprocess, "run", return_value=mock.Mock(returncode=7)),
                contextlib.redirect_stderr(stderr_timed),
            ):
                rc_timed = stockfish_match.main(real_base + ["--movetime-ms", "100"])
            self.assertEqual(rc_timed, 7)
            self.assertEqual(stderr_timed.getvalue(), "")

            stderr_err = io.StringIO()
            with (
                mock.patch.object(stockfish_match, "build_command", side_effect=stockfish_match.MatchToolError("no pwsh")),
                contextlib.redirect_stderr(stderr_err),
            ):
                rc_err = stockfish_match.main(real_base + ["--nodes", "1000"])
            self.assertEqual(rc_err, 2)
            self.assertIn("stockfish_match: error: no pwsh", stderr_err.getvalue())

    def test_main_validates_paths_and_evaluator_mode_upfront(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            koi = root / "koi.exe"
            sf = root / "stockfish.exe"
            koi.write_bytes(b"koi")
            sf.write_bytes(b"sf")
            out_file = root / "not-a-dir"
            out_file.write_text("file", encoding="utf-8")
            subdir = root / "subdir"
            subdir.mkdir()

            cases = [
                (["--koi", str(root / "missing.exe"), "--stockfish", str(sf), "--nodes", "100"], "--koi file not found"),
                (["--koi", str(subdir), "--stockfish", str(sf), "--nodes", "100"], "--koi must be a regular file"),
                (["--koi", str(koi), "--stockfish", str(subdir), "--nodes", "100"], "--stockfish must be a regular file"),
                (["--koi", str(koi), "--stockfish", str(sf), "--opening-file", str(subdir), "--nodes", "100"], "--opening-file must be a regular file"),
                (["--koi", str(koi), "--stockfish", str(sf), "--output-directory", str(out_file), "--nodes", "100"], "--output-directory points to an existing regular file"),
                (["--koi", str(koi), "--stockfish", str(sf), "--koi-evaluator-mode", "nnue-v11", "--nodes", "100"], "requires --koi-eval-file"),
            ]
            for argv, expected_error in cases:
                with self.subTest(expected_error=expected_error):
                    stderr_buf = io.StringIO()
                    with (
                        mock.patch.object(stockfish_match.subprocess, "run") as run_mock,
                        contextlib.redirect_stderr(stderr_buf),
                    ):
                        rc = stockfish_match.main(argv)
                    self.assertEqual(rc, 2)
                    self.assertIn(expected_error, stderr_buf.getvalue())
                    run_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
