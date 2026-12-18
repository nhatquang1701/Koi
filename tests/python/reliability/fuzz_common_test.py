"""Unit tests for the shared reliability fuzzer harness (_fuzz_common.py)."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(REPO_ROOT / "tests" / "python" / "reliability"))

import _fuzz_common as fc  # noqa: E402


class FuzzCommonTests(unittest.TestCase):
    def test_bestmove_regex_matches_legal_and_null_and_rejects_malformed(self) -> None:
        for valid in (
            "bestmove e2e4",
            "bestmove a7a8q",
            "bestmove e2e4 ponder e7e5",
            "bestmove h7h8n ponder g8f6",
            "bestmove 0000",
        ):
            self.assertIsNotNone(fc.BESTMOVE_RE.fullmatch(valid), valid)

        for invalid in (
            "bestmove",
            "bestmove e2e9",
            "bestmove a7a8k",
            "bestmove e2e4 extra",
            "bestmove e2e4 ponder 0000",
        ):
            self.assertIsNone(fc.BESTMOVE_RE.fullmatch(invalid), invalid)

    def test_load_fixture_lines_strips_blanks_and_handles_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            fixture = root / "fens.txt"
            fixture.write_text("  line one  \n\n   \nline two\n", encoding="utf-8")
            self.assertEqual(fc.load_fixture_lines(fixture), ["line one", "line two"])
            self.assertEqual(fc.load_fixture_lines(root / "missing.txt"), [])

    def test_check_uci_stdout_and_extra_validator(self) -> None:
        valid_out = "\n".join(
            [
                "id name Koi 2.0.0",
                "option name Hash type spin default 512 min 1 max 32768",
                "uciok",
                "readyok",
                "info depth 1 score cp 12 nodes 20 pv e2e4",
                "bestmove e2e4",
            ]
        )
        self.assertEqual(fc.check_uci_stdout(valid_out), [])

        mixed_out = valid_out + "\nCUSTOM_MARKER\nstray junk\n"
        self.assertEqual(len(fc.check_uci_stdout(mixed_out)), 2)
        errors = fc.check_uci_stdout(mixed_out, extra_validator=lambda line: line == "CUSTOM_MARKER")
        self.assertEqual(errors, ["non-UCI stdout: 'stray junk'"])

    def test_check_bestmoves_exact_and_multi_modes(self) -> None:
        moves, errs = fc.check_bestmoves("uciok\nbestmove e2e4\n", exact_one=True)
        self.assertEqual(moves, ["bestmove e2e4"])
        self.assertEqual(errs, [])

        _, zero_errs = fc.check_bestmoves("uciok\n", exact_one=True)
        self.assertEqual(len(zero_errs), 1)

        _, two_errs = fc.check_bestmoves("bestmove e2e4\nbestmove d2d4\n", exact_one=True)
        self.assertEqual(len(two_errs), 1)

        multi_moves, multi_errs = fc.check_bestmoves("bestmove e2e4\nbestmove d2d4\n", exact_one=False)
        self.assertEqual(len(multi_moves), 2)
        self.assertEqual(multi_errs, [])

        _, bad_move_errs = fc.check_bestmoves("bestmove z9z9\n", exact_one=False)
        self.assertEqual(len(bad_move_errs), 1)

    def test_check_stderr_separates_expected_position_errors_from_unexpected(self) -> None:
        bad, saw_pos = fc.check_stderr("UCI position error: bad fen\n")
        self.assertEqual(bad, [])
        self.assertTrue(saw_pos)

        bad2, saw_pos2 = fc.check_stderr("UCI position error: bad fen\nAssertion failed\n")
        self.assertEqual(bad2, ["Assertion failed"])
        self.assertTrue(saw_pos2)

        bad3, saw_pos3 = fc.check_stderr("")
        self.assertEqual(bad3, [])
        self.assertFalse(saw_pos3)

    def test_is_valid_uci_stdout_line_and_zero_bestmove_multi_mode(self) -> None:
        for valid in ("", "id author Koi", "option name Hash", "info string ok", "uciok", "readyok", "bestmove e2e4"):
            self.assertTrue(fc.is_valid_uci_stdout_line(valid), valid)
        for invalid in ("uciok extra", "readyok!", "id", "bestmove", "option", "error: boom"):
            self.assertFalse(fc.is_valid_uci_stdout_line(invalid), invalid)

        moves, errs = fc.check_bestmoves("uciok\nreadyok\n", exact_one=False)
        self.assertEqual(moves, [])
        self.assertEqual(errs, ["expected at least one bestmove"])

    def test_run_fuzz_suite_passing_writes_summary_and_extra_fields(self) -> None:
        class FakePool:
            def __init__(self, processes: int) -> None:
                self.processes = processes

            def __enter__(self) -> "FakePool":
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

            def imap_unordered(self, fn, iterable):
                for cfg in iterable:
                    yield fn(cfg)

        def run_case(cfg: dict) -> dict:
            return {
                "case": cfg["case"],
                "timeout": False,
                "exit": 0,
                "bad_stderr": [],
                "bad_stdout": [],
                "tokens": cfg["case"] + 1,
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            engine_path = root / "koi.exe"
            engine_path.write_text("", encoding="utf-8")
            out_path = root / "nested" / "report.json"
            buf = io.StringIO()
            with mock.patch.object(fc.mp, "Pool", FakePool):
                with contextlib.redirect_stdout(buf):
                    rc = fc.run_fuzz_suite(
                        run_case,
                        default_cases=3,
                        default_workers=2,
                        fail_detail_fn=lambda r: f"case={r['case']}",
                        extra_summary_fn=lambda rows: {"total_tokens": sum(r["tokens"] for r in rows)},
                        argv=["--engine", str(engine_path), "--cases", "3", "--workers", "0", "--out", str(out_path)],
                    )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["summary"]["cases"], 3)
            self.assertEqual(payload["summary"]["timeouts"], 0)
            self.assertEqual(payload["summary"]["nonzero_exits"], 0)
            self.assertEqual(payload["summary"]["unexpected_stderr"], 0)
            self.assertEqual(payload["summary"]["bad_stdout"], 0)
            self.assertEqual(payload["summary"]["total_tokens"], 6)
            self.assertEqual(len(payload["results"]), 3)

    def test_run_fuzz_suite_reports_failures_and_respects_count_nonzero_exits(self) -> None:
        class FakePool:
            def __init__(self, processes: int) -> None:
                self.processes = processes

            def __enter__(self) -> "FakePool":
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

            def imap_unordered(self, fn, iterable):
                for cfg in iterable:
                    yield fn(cfg)

        cases = [
            {"case": 0, "timeout": True, "exit": None, "bad_stderr": [], "bad_stdout": []},
            {"case": 1, "timeout": False, "exit": 1, "bad_stderr": ["crash"], "bad_stdout": ["junk"]},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            engine_path = root / "koi.exe"
            engine_path.write_text("", encoding="utf-8")
            out_fail = root / "fail.json"
            buf = io.StringIO()
            with mock.patch.object(fc.mp, "Pool", FakePool):
                with contextlib.redirect_stdout(buf):
                    rc = fc.run_fuzz_suite(
                        lambda cfg: cases[cfg["case"]],
                        default_cases=2,
                        default_workers=1,
                        fail_detail_fn=lambda r: f"exit={r['exit']}",
                        argv=["--engine", str(engine_path), "--cases", "2", "--workers", "1", "--out", str(out_fail)],
                    )
            self.assertEqual(rc, 2)
            self.assertIn("FAIL case 0: exit=None", buf.getvalue())
            self.assertIn("FAIL case 1: exit=1", buf.getvalue())
            summary = json.loads(out_fail.read_text(encoding="utf-8"))["summary"]
            self.assertEqual(summary["timeouts"], 1)
            self.assertEqual(summary["nonzero_exits"], 1)
            self.assertEqual(summary["unexpected_stderr"], 1)
            self.assertEqual(summary["bad_stdout"], 1)

            # When count_nonzero_exits=False and only exit code is nonzero, suite still passes.
            out_ok = root / "nonzero_ok.json"
            with mock.patch.object(fc.mp, "Pool", FakePool):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc_ok = fc.run_fuzz_suite(
                        lambda cfg: {"case": cfg["case"], "timeout": False, "exit": 3, "bad_stderr": [], "bad_stdout": []},
                        default_cases=1,
                        default_workers=1,
                        fail_detail_fn=lambda r: "",
                        count_nonzero_exits=False,
                        argv=["--engine", str(engine_path), "--cases", "1", "--workers", "1", "--out", str(out_ok)],
                    )
            self.assertEqual(rc_ok, 0)
            summary_ok = json.loads(out_ok.read_text(encoding="utf-8"))["summary"]
            self.assertNotIn("nonzero_exits", summary_ok)

    def test_bestmove_promotions_crlf_output_and_custom_summary_fail_keys(self) -> None:
        for promo in ("n", "b", "r", "q"):
            self.assertIsNotNone(fc.BESTMOVE_RE.fullmatch(f"bestmove e7e8{promo}"))
            self.assertIsNotNone(fc.BESTMOVE_RE.fullmatch(f"bestmove e7e8{promo} ponder a2a1{promo}"))
        for invalid in ("bestmove e7e8Q", "bestmove e7e8p", "bestmove e2e4 ponder", "bestmove 0000 ponder e7e5"):
            if invalid == "bestmove 0000 ponder e7e5":
                self.assertIsNotNone(fc.BESTMOVE_RE.fullmatch(invalid))
            else:
                self.assertIsNone(fc.BESTMOVE_RE.fullmatch(invalid), invalid)

        _, malformed_exact = fc.check_bestmoves("bestmove e2e9\n", exact_one=True)
        self.assertEqual(len(malformed_exact), 1)
        self.assertIn("invalid bestmove", malformed_exact[0])

        self.assertEqual(fc.check_uci_stdout("uciok\r\n\r\nreadyok\r\nbestmove e2e4\r\n"), [])

        bad_err, saw_pos = fc.check_stderr("\nUCI position error: bad 1\nboom 1\nUCI position error: bad 2\nboom 2\n")
        self.assertTrue(saw_pos)
        self.assertEqual(bad_err, ["boom 1", "boom 2"])

        class FakePool:
            def __init__(self, processes: int) -> None:
                self.processes = processes

            def __enter__(self) -> "FakePool":
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

            def imap_unordered(self, fn, iterable):
                for cfg in iterable:
                    yield fn(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            engine_path = root / "koi.exe"
            engine_path.write_text("", encoding="utf-8")
            out_path = root / "custom_fail.json"
            buf = io.StringIO()
            with mock.patch.object(fc.mp, "Pool", FakePool), contextlib.redirect_stdout(buf):
                rc = fc.run_fuzz_suite(
                    lambda cfg: {
                        "case": cfg["case"],
                        "timeout": False,
                        "exit": 0,
                        "bad_stderr": [],
                        "bad_stdout": [],
                        "illegal_moves": 1 if cfg["case"] == 0 else 0,
                    },
                    default_cases=2,
                    default_workers=1,
                    fail_detail_fn=lambda r: "",
                    extra_summary_fn=lambda rows: {"illegal_moves": sum(r["illegal_moves"] for r in rows)},
                    summary_fail_keys=("timeouts", "nonzero_exits", "unexpected_stderr", "bad_stdout", "illegal_moves"),
                    argv=["--engine", str(engine_path), "--cases", "2", "--workers", "1", "--out", str(out_path)],
                )
            self.assertEqual(rc, 2)
            self.assertIn("progress 2/2 (100%)", buf.getvalue())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["summary"]["illegal_moves"], 1)

    def test_run_fuzz_suite_rejects_bad_cases_missing_engine_and_bad_out_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            engine_path = root / "koi.exe"
            engine_path.write_text("", encoding="utf-8")
            existing_dir = root / "dir"
            existing_dir.mkdir()
            blocker = root / "blocker"
            blocker.write_text("x", encoding="utf-8")
            out_path = root / "report.json"

            def _should_not_run(_cfg: dict) -> dict:
                raise AssertionError("worker must not execute on invalid CLI inputs")

            for argv, expected_err in (
                (["--engine", str(engine_path), "--cases", "0", "--out", str(out_path)], "--cases"),
                (["--engine", str(engine_path), "--cases", "-3", "--out", str(out_path)], "--cases"),
                (["--engine", str(root / "missing.exe"), "--cases", "1", "--out", str(out_path)], "engine executable"),
                (["--engine", str(existing_dir), "--cases", "1", "--out", str(out_path)], "engine executable"),
                (["--engine", str(engine_path), "--cases", "1", "--out", str(existing_dir)], "not a regular file"),
                (["--engine", str(engine_path), "--cases", "1", "--out", str(engine_path)], "must not overwrite --engine"),
                (
                    ["--engine", str(engine_path), "--cases", "1", "--out", str(root / "KOI.EXE")],
                    "must not overwrite --engine",
                )
                if sys.platform == "win32"
                else (
                    ["--engine", str(engine_path), "--cases", "1", "--out", str(root / "." / "koi.exe")],
                    "must not overwrite --engine",
                ),
                (["--engine", str(engine_path), "--cases", "1", "--out", str(blocker / "report.json")], "cannot create output directory"),
            ):
                with self.subTest(argv=argv):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        rc = fc.run_fuzz_suite(
                            _should_not_run,
                            default_cases=1,
                            default_workers=1,
                            fail_detail_fn=lambda r: "",
                            argv=argv,
                        )
                    self.assertEqual(rc, 2)
                    self.assertIn(expected_err, err.getvalue())

    def test_windows_creationflags_and_atomic_report_write_cleanup(self) -> None:
        with mock.patch.object(fc.sys, "platform", "linux"):
            self.assertEqual(fc.windows_creationflags(), {})
        with mock.patch.object(fc.sys, "platform", "win32"), mock.patch.object(
            fc.subprocess, "CREATE_NO_WINDOW", 0x08000000, create=True
        ):
            self.assertEqual(fc.windows_creationflags(), {"creationflags": 0x08000000})

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "report.json"
            target.write_text('{"old": true}\n', encoding="utf-8")

            with mock.patch.object(fc.os, "replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    fc._write_text_atomic(target, '{"new": true}\n')
            self.assertEqual(target.read_text(encoding="utf-8"), '{"old": true}\n')
            self.assertEqual(list(root.iterdir()), [target])

            fc._write_text_atomic(target, '{"new": true}\n')
            self.assertEqual(target.read_text(encoding="utf-8"), '{"new": true}\n')
            self.assertEqual(list(root.iterdir()), [target])


if __name__ == "__main__":
    unittest.main()
