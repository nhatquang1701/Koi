from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
MODULE_PATH = ROOT / "tools" / "measurement" / "uci_benchmark.py"
SPEC = importlib.util.spec_from_file_location("uci_benchmark", MODULE_PATH)
uci_benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(uci_benchmark)


FAKE_ENGINE = r'''import sys
import os
import threading
import time

mode = os.environ.get("FAKE_UCI_MODE", "normal")
ready_count = 0
stop_chatter = threading.Event()

def start_chatter():
    stop_chatter.clear()
    def write_lines():
        deadline = time.monotonic() + 5.0
        while not stop_chatter.is_set() and time.monotonic() < deadline:
            print("info string still working", flush=True)
            stop_chatter.wait(0.005)
    threading.Thread(target=write_lines, daemon=True).start()

print("id name Fake UCI Engine", flush=True)
print("id author Koi benchmark test", flush=True)
for line in sys.stdin:
    command = line.strip()
    event_log = os.environ.get("FAKE_UCI_EVENT_LOG")
    if event_log:
        with open(event_log, "a", encoding="utf-8") as stream:
            stream.write(command + "\n")
    if command == "uci":
        print("option name Hash type spin default 16 min 1 max 65536", flush=True)
        print("option name Threads type spin default 1 min 1 max 512", flush=True)
        if mode == "chatter-handshake":
            start_chatter()
        else:
            print("uciok", flush=True)
    elif command == "isready":
        ready_count += 1
        if mode == "chatter-ready" and ready_count == 2:
            start_chatter()
        else:
            print("readyok", flush=True)
    elif command.startswith("go depth ") or command.startswith("go movetime "):
        if mode == "invalid-position":
            print("info string invalid position", flush=True)
        elif mode == "chatter-search":
            start_chatter()
        elif mode == "interim-rows":
            print("info depth 1 time 2 nodes 10 nps 5000", flush=True)
            print("info depth 2 nodes 30", flush=True)
            print("info depth 2 time 5 nodes 30 nps 6000", flush=True)
            print("info depth 2 time 9 nodes 99 nps 11000", flush=True)
            print("bestmove e2e4", flush=True)
        else:
            print("info depth 1 time 2 nodes 10 nps 5000", flush=True)
            print("info depth 2 time 5 nodes 30 nps 6000", flush=True)
            print("info depth 2 currmove e2e4 currmovenumber 1", flush=True)
            print("bestmove e2e4", flush=True)
    elif command == "go infinite":
        if mode == "invalid-position":
            print("info string invalid position", flush=True)
        elif mode == "chatter-search":
            start_chatter()
        else:
            print("info depth 1 time 2 nodes 10 nps 5000", flush=True)
            print("info depth 2 time 5 nodes 30 nps 6000", flush=True)
    elif command == "stop":
        stop_chatter.set()
        print("bestmove e2e4", flush=True)
    elif command == "quit":
        stop_chatter.set()
        break
'''


class UciBenchmarkReportTest(unittest.TestCase):
    def test_report_captures_sequential_runs_and_provenance_from_fake_engines(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            engine_path = temp / "fake_uci_engine.py"
            engine_path.write_text(FAKE_ENGINE, encoding="utf-8")
            corpus_path = temp / "positions.fen"
            corpus_bytes = (
                b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n"
                b"rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2\n"
            )
            corpus_path.write_bytes(corpus_bytes)
            output_path = temp / "report.json"
            event_log = temp / "uci-events.log"

            with mock.patch.dict(os.environ, {"FAKE_UCI_EVENT_LOG": str(event_log)}):
                report = uci_benchmark.run_benchmark(
                    engines=[("koi", [sys.executable, str(engine_path)]),
                             ("stockfish", [sys.executable, str(engine_path)])],
                    corpus_path=corpus_path,
                    source_revision="abc1234",
                    output_path=output_path,
                )

            self.assertEqual(report["schema"], "koi-uci-benchmark-v2")
            self.assertEqual(report["source_revision"], "abc1234")
            self.assertEqual(report["corpus"]["sha256"], hashlib.sha256(corpus_bytes).hexdigest())
            self.assertEqual(report["settings"], {
                "hash_mb": 512, "depth": 12, "movetime_ms": None,
                "movetime_policy": None,
                "threads": [1, 4], "timeout_seconds": 30,
            })
            self.assertEqual([run["engine"] for run in report["runs"]],
                             ["koi", "koi", "stockfish", "stockfish"])
            self.assertEqual([run["options"]["Threads"] for run in report["runs"]], [1, 4, 1, 4])

            run = report["runs"][0]
            self.assertEqual(run["engine_id"], {"name": "Fake UCI Engine", "author": "Koi benchmark test"})
            executable_path = Path(run["executable"]["path"])
            self.assertEqual(run["executable"]["sha256"], hashlib.sha256(executable_path.read_bytes()).hexdigest())
            self.assertEqual(run["completed_depth"], 2)
            self.assertEqual(run["positions"][0]["bestmove"], "e2e4")
            self.assertEqual(run["positions"][0]["go_command"], "go depth 12")
            self.assertEqual(run["positions"][0]["depth_rows"], [
                {"depth": 1, "nodes": 10, "nps": 5000, "time_ms": 2},
                {"depth": 2, "nodes": 30, "nps": 6000, "time_ms": 5},
            ])
            self.assertIn("host", report)
            self.assertIn("cpu", report["host"])
            self.assertIn("os", report["host"])
            self.assertIn("ram_bytes", report["host"])
            self.assertIn("peak_rss_bytes", run)
            self.assertEqual(run["advertised_options"], ["Hash", "Threads"])
            events = event_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(events[:7], [
                "uci", "setoption name Hash value 512", "setoption name Threads value 1",
                "isready", "ucinewgame", "isready",
                "position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            ])
            self.assertEqual(events[7], "go depth 12")
            self.assertEqual(events[8:12], [
                "ucinewgame", "isready",
                "position fen rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
                "go depth 12",
            ])
            self.assertEqual(json.loads(output_path.read_text(encoding="utf-8")), report)

    def test_fixed_movetime_stops_infinite_search_at_the_requested_deadline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            engine_path = temp / "fake_uci_engine.py"
            engine_path.write_text(FAKE_ENGINE, encoding="utf-8")
            corpus_path = temp / "positions.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")
            event_log = temp / "uci-events.log"

            with mock.patch.dict(os.environ, {"FAKE_UCI_EVENT_LOG": str(event_log)}):
                report = uci_benchmark.run_benchmark(
                    engines=[("koi", [sys.executable, str(engine_path)])],
                    corpus_path=corpus_path,
                    source_revision="abc1234",
                    movetime_ms=50,
                )

            self.assertEqual(report["schema"], "koi-uci-benchmark-v2")
            self.assertEqual(report["settings"], {
                "hash_mb": 512, "depth": None, "movetime_ms": 50,
                "movetime_policy": "external_stop",
                "threads": [1, 4], "timeout_seconds": 30,
            })
            events = event_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(events.count("go infinite"), 2)
            self.assertEqual(events.count("stop"), 2)
            self.assertTrue(all(position["stop_sent"] for run in report["runs"]
                                for position in run["positions"]))
            # No upper bound on search_elapsed_ms: a starved shared runner can
            # delay the stop-wait wake by over 150 ms with no engine misbehavior.
            # Budget adherence is the >= 40 lower bound (stop_sent_at can only be
            # stamped at or after the 50 ms deadline); stop discipline is the
            # stop_latency_ms bound below.
            self.assertTrue(all(40 <= position["search_elapsed_ms"]
                                for run in report["runs"] for position in run["positions"]))
            self.assertTrue(all(position["time_to_bestmove_ms"] < 500
                                for run in report["runs"] for position in run["positions"]))
            self.assertTrue(all(position["stop_latency_ms"] < 200
                                for run in report["runs"] for position in run["positions"]))
            self.assertNotIn("go depth 12", events)
            self.assertTrue(all(run["positions"][0]["bestmove"] == "e2e4" for run in report["runs"]))
            self.assertTrue(all(run["positions"][0]["go_command"] == "go infinite"
                                for run in report["runs"]))

    def test_last_complete_depth_row_wins_over_an_earlier_interim_row(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            engine_path = temp / "fake_uci_engine.py"
            engine_path.write_text(FAKE_ENGINE, encoding="utf-8")
            corpus_path = temp / "one.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"FAKE_UCI_MODE": "interim-rows"}):
                report = uci_benchmark.run_benchmark(
                    engines=[("koi", [sys.executable, str(engine_path)])],
                    corpus_path=corpus_path,
                    source_revision="abc1234",
                )

            # Depth 2 first arrives incomplete (no time), then complete, then a
            # later interim-style duplicate.  The completed iteration is the last
            # complete row, so it must win over the earlier one.
            self.assertEqual(report["runs"][0]["positions"][0]["depth_rows"], [
                {"depth": 1, "nodes": 10, "nps": 5000, "time_ms": 2},
                {"depth": 2, "nodes": 99, "nps": 11000, "time_ms": 9},
            ])

    def test_named_fen_corpus_is_normalized_before_engine_launch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = Path(temp_dir) / "named-positions.txt"
            fen_one = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
            fen_two = "8/8/8/8/8/8/8/K6k w - - 0 1"
            corpus_path.write_text(
                f"# name|FEN\nopening|{fen_one}\nendgame|{fen_two}\n",
                encoding="utf-8",
            )

            self.assertEqual(uci_benchmark._read_corpus(corpus_path), [fen_one, fen_two])

    def test_engine_fen_rejection_fails_with_position_context(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            engine_path = temp / "fake_uci_engine.py"
            engine_path.write_text(FAKE_ENGINE, encoding="utf-8")
            corpus_path = temp / "one.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"FAKE_UCI_MODE": "invalid-position"}):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"koi Threads=1 position 1/1.*rejected FEN",
                ):
                    uci_benchmark.run_benchmark(
                        engines=[("koi", [sys.executable, str(engine_path)])],
                        corpus_path=corpus_path,
                        source_revision="abc1234",
                        timeout_seconds=0.5,
                    )

    def test_refuses_to_search_when_engine_does_not_advertise_required_options(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            engine_path = temp / "missing_threads.py"
            engine_path.write_text(FAKE_ENGINE.replace(
                '        print("option name Threads type spin default 1 min 1 max 512", flush=True)\n',
                "",
            ), encoding="utf-8")
            corpus_path = temp / "one.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")
            event_log = temp / "events.log"

            with mock.patch.dict(os.environ, {"FAKE_UCI_EVENT_LOG": str(event_log)}):
                with self.assertRaisesRegex(RuntimeError, "does not advertise required UCI option.*Threads"):
                    uci_benchmark.run_benchmark(
                        engines=[("koi", [sys.executable, str(engine_path)])],
                        corpus_path=corpus_path,
                        source_revision="abc1234",
                    )

            self.assertNotIn("go depth", event_log.read_text(encoding="utf-8"))

    def test_rejects_engine_options_with_wrong_type_or_out_of_range_values(self):
        invalid_declarations = [
            (
                "threads-wrong-type",
                'option name Threads type spin default 1 min 1 max 512',
                'option name Threads type check default true',
            ),
            (
                "threads-out-of-range",
                'option name Threads type spin default 1 min 1 max 512',
                'option name Threads type spin default 2 min 2 max 4',
            ),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            corpus_path = temp / "one.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")
            for name, old_declaration, invalid_declaration in invalid_declarations:
                with self.subTest(name=name):
                    engine_path = temp / f"{name}.py"
                    engine_path.write_text(FAKE_ENGINE.replace(old_declaration, invalid_declaration), encoding="utf-8")
                    event_log = temp / f"{name}.log"
                    with mock.patch.dict(os.environ, {"FAKE_UCI_EVENT_LOG": str(event_log)}):
                        with self.assertRaisesRegex(RuntimeError, "Threads.*(spin|range|value)"):
                            uci_benchmark.run_benchmark(
                                engines=[("koi", [sys.executable, str(engine_path)])],
                                corpus_path=corpus_path,
                                source_revision="abc1234",
                            )
                    self.assertNotIn("go depth", event_log.read_text(encoding="utf-8"))

    def test_continuous_engine_output_cannot_extend_protocol_deadlines(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            engine_path = temp / "chattering_engine.py"
            engine_path.write_text(FAKE_ENGINE, encoding="utf-8")
            corpus_path = temp / "one.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")

            for mode in ("chatter-handshake", "chatter-ready", "chatter-search"):
                with self.subTest(mode=mode):
                    event_log = temp / f"{mode}.log"
                    with mock.patch.dict(os.environ, {
                        "FAKE_UCI_EVENT_LOG": str(event_log),
                        "FAKE_UCI_MODE": mode,
                    }):
                        started = time.monotonic()
                        with self.assertRaises(TimeoutError) as caught:
                            uci_benchmark.run_benchmark(
                                engines=[("koi", [sys.executable, str(engine_path)])],
                                corpus_path=corpus_path,
                                source_revision="abc1234",
                                timeout_seconds=0.35,
                            )
                    if mode == "chatter-search":
                        self.assertIn("koi Threads=1 position 1/1", str(caught.exception))
                    elapsed = time.monotonic() - started
                    self.assertLess(elapsed, 2.0, f"{mode} exceeded its protocol deadline: {elapsed:.3f}s")
                    self.assertIn("quit", event_log.read_text(encoding="utf-8"),
                                  f"runner did not cleanly stop engine in {mode}")

    def test_rejects_an_empty_fen_corpus_before_starting_an_engine(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = Path(temp_dir) / "empty.fen"
            corpus_path.write_text("# only a comment\n\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "no FEN positions"):
                uci_benchmark.run_benchmark(
                    engines=[("koi", [sys.executable, "must-not-be-launched.py"])],
                    corpus_path=corpus_path,
                    source_revision="abc1234",
                )

    def test_peak_rss_supports_darwin_ps_sampling(self):
        samples = [" 2048\n", " 4096\n", " 3072\n"]
        index = 0

        def fake_ps(*_args, **_kwargs):
            nonlocal index
            out = samples[min(index, len(samples) - 1)]
            index += 1
            return mock.Mock(returncode=0, stdout=out)

        with mock.patch.object(uci_benchmark.sys, "platform", "darwin"), \
                mock.patch.object(uci_benchmark.subprocess, "run", side_effect=fake_ps):
            rss = uci_benchmark._PeakRss(12345)
            rss._sample()
            summary = rss.close()

        self.assertEqual(
            summary,
            {"bytes": 4096 * 1024, "supported": True, "method": "macos_ps_rss"},
        )

    def test_peak_rss_close_joins_worker_before_final_sample_and_clears_handle(self):
        events: list[str] = []
        rss = object.__new__(uci_benchmark._PeakRss)
        rss.pid = 12345
        rss.value = 1024
        rss.supported = True
        rss.method = "windows_peak_working_set"
        rss._handle = 42
        rss._stop = mock.Mock()
        rss._stop.set.side_effect = lambda: events.append("stop")
        rss._thread = mock.Mock()
        rss._thread.join.side_effect = lambda timeout=None: events.append("join")
        rss._thread.is_alive.return_value = False
        rss._sample = mock.Mock(side_effect=lambda: events.append("sample"))

        fake_kernel32 = mock.Mock()
        fake_kernel32.CloseHandle.side_effect = lambda h: events.append(f"close:{h}")
        fake_windll = mock.Mock(kernel32=fake_kernel32)
        with mock.patch.object(uci_benchmark.ctypes, "windll", fake_windll, create=True):
            summary = rss.close()
            rss.close()

        self.assertEqual(events[:4], ["stop", "join", "sample", "close:42"])
        self.assertEqual(events.count("close:42"), 1)
        self.assertIsNone(rss._handle)
        self.assertEqual(summary["bytes"], 1024)

    def test_peak_rss_marks_unsupported_when_windows_open_process_returns_null(self):
        fake_kernel32 = mock.Mock()
        fake_kernel32.OpenProcess.return_value = 0
        fake_psapi = mock.Mock()
        fake_windll = mock.Mock(kernel32=fake_kernel32, psapi=fake_psapi)
        with mock.patch.object(uci_benchmark.sys, "platform", "win32"), \
                mock.patch.object(uci_benchmark.os, "name", "nt"), \
                mock.patch.object(uci_benchmark.ctypes, "windll", fake_windll, create=True):
            rss = uci_benchmark._PeakRss(12345)
            summary = rss.close()

        self.assertEqual(summary, {"bytes": None, "supported": False, "method": None})
        fake_kernel32.CloseHandle.assert_not_called()

    @staticmethod
    def _write_fake_bench_wrappers(temp: Path) -> dict[str, Path]:
        fake_engine = """
import json
import os
import sys

role = sys.argv[1]
log_path = os.environ.get("BENCH_ENV_LOG")
if log_path:
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "role": role,
            "KOI_EVALUATOR": os.environ.get("KOI_EVALUATOR"),
            "KOI_NNUE_PATH": os.environ.get("KOI_NNUE_PATH"),
        }) + "\\n")

for raw in sys.stdin:
    line = raw.strip()
    if line == "uci":
        print("id name Fake " + role)
        print("id author Test")
        print("option name Threads type spin default 1 min 1 max 8")
        print("option name Hash type spin default 16 min 1 max 1024")
        print("uciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("go "):
        print("info depth 1 nodes 1 nps 1000 time 1 pv a1a2", flush=True)
        print("bestmove a1a2", flush=True)
    elif line == "quit":
        break
""".lstrip()
        script = temp / "fake_bench.py"
        script.write_text(fake_engine, encoding="utf-8")
        wrappers: dict[str, Path] = {}
        for role in ("koi", "stockfish"):
            if sys.platform == "win32":
                cmd = temp / f"{role}.cmd"
                cmd.write_text(f'@"{sys.executable}" "{script}" {role}\n', encoding="utf-8")
            else:
                cmd = temp / f"{role}.sh"
                cmd.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" {role}\n', encoding="utf-8")
                cmd.chmod(0o755)
            wrappers[role] = cmd
        return wrappers

    def test_evaluator_flags_forward_env_only_to_koi_and_reject_invalid_inputs(self):
        with tempfile.TemporaryDirectory(prefix="koi bench env ") as temp_dir:
            temp = Path(temp_dir)
            wrappers = self._write_fake_bench_wrappers(temp)
            corpus_path = temp / "one.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")
            eval_file = temp / "net.nnue"
            eval_file.write_bytes(b"KOI-NNUE")
            env_log = temp / "env.jsonl"
            base_args = [
                "--koi", str(wrappers["koi"]),
                "--stockfish", str(wrappers["stockfish"]),
                "--fen-corpus", str(corpus_path),
                "--source-revision", "abc1234",
            ]

            with mock.patch.dict(os.environ, {"BENCH_ENV_LOG": str(env_log)}, clear=False):
                os.environ.pop("KOI_EVALUATOR", None)
                os.environ.pop("KOI_NNUE_PATH", None)
                self.assertEqual(
                    uci_benchmark.main([*base_args, "--output", str(temp / "hce.json"), "--hce"]),
                    0,
                )
            entries = [json.loads(line) for line in env_log.read_text(encoding="utf-8").splitlines()]
            koi_entries = [e for e in entries if e["role"] == "koi"]
            sf_entries = [e for e in entries if e["role"] == "stockfish"]
            self.assertTrue(koi_entries and all(e["KOI_EVALUATOR"] == "hce" for e in koi_entries))
            self.assertTrue(sf_entries and all(e["KOI_EVALUATOR"] is None for e in sf_entries))

            env_log.unlink()
            with mock.patch.dict(os.environ, {"BENCH_ENV_LOG": str(env_log)}, clear=False):
                self.assertEqual(
                    uci_benchmark.main([
                        *base_args, "--output", str(temp / "nnue.json"),
                        "--koi-eval-file", str(eval_file),
                    ]),
                    0,
                )
            entries = [json.loads(line) for line in env_log.read_text(encoding="utf-8").splitlines()]
            koi_entries = [e for e in entries if e["role"] == "koi"]
            self.assertTrue(
                koi_entries
                and all(
                    e["KOI_EVALUATOR"] == "nnue" and e["KOI_NNUE_PATH"] == str(eval_file.resolve())
                    for e in koi_entries
                )
            )

            for out_name, bad_flags in (
                ("missing.json", ["--koi-eval-file", str(temp / "missing.nnue")]),
                ("conflict.json", ["--hce", "--koi-eval-file", str(eval_file)]),
            ):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    uci_benchmark.main([*base_args, "--output", str(temp / out_name), *bad_flags])
                self.assertEqual(raised.exception.code, 2)

    def test_ram_bytes_uses_sysctl_on_darwin(self):
        with mock.patch.object(uci_benchmark.sys, "platform", "darwin"), \
             mock.patch.object(uci_benchmark.os, "name", "posix"):
            with mock.patch.object(
                uci_benchmark.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout="17179869184\n"),
            ) as mocked_run:
                self.assertEqual(uci_benchmark._ram_bytes(), 17179869184)
                mocked_run.assert_called_once_with(
                    ["sysctl", "-n", "hw.memsize"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=1,
                    check=False,
                )

            with mock.patch.object(
                uci_benchmark.subprocess,
                "run",
                return_value=mock.Mock(returncode=1, stdout=""),
            ):
                self.assertIsNone(uci_benchmark._ram_bytes())

            with mock.patch.object(uci_benchmark.subprocess, "run", side_effect=OSError("no sysctl")):
                self.assertIsNone(uci_benchmark._ram_bytes())

    def test_parse_info_ignores_info_string_and_rejects_nonfinite_timeout(self):
        self.assertIsNone(
            uci_benchmark._parse_info("info string book move e2e4 depth 1 nodes 50 nps 1000 time 1")
        )
        self.assertEqual(
            uci_benchmark._parse_info("info depth 4 nodes 100 nps 2000 time 50 pv e2e4 e7e5"),
            {"depth": 4, "nodes": 100, "nps": 2000, "time_ms": 50},
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus_path = Path(temp_dir) / "one.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")
            for bad_timeout in (float("nan"), float("inf"), -1.0):
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    uci_benchmark.run_benchmark(
                        engines=[("koi", [sys.executable, "unused.py"])],
                        corpus_path=corpus_path,
                        source_revision="abc1234",
                        timeout_seconds=bad_timeout,
                    )

    def test_search_position_rejects_koi_invalid_fen_diagnostic(self):
        fake_engine_code = (
            "import sys\n"
            "for raw in sys.stdin:\n"
            "    line = raw.strip()\n"
            "    if line == 'uci':\n"
            "        print('id name Fake Koi', flush=True)\n"
            "        print('option name Hash type spin default 64 min 1 max 1024', flush=True)\n"
            "        print('option name Threads type spin default 1 min 1 max 16', flush=True)\n"
            "        print('uciok', flush=True)\n"
            "    elif line == 'isready':\n"
            "        print('readyok', flush=True)\n"
            "    elif line.startswith('position fen '):\n"
            "        print('info string invalid FEN', flush=True)\n"
            "    elif line.startswith('go '):\n"
            "        print('bestmove e2e4', flush=True)\n"
            "    elif line == 'quit':\n"
            "        break\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            fake_engine = root / "fake_koi.py"
            fake_engine.write_text(fake_engine_code, encoding="utf-8")
            corpus_path = root / "bad.fen"
            corpus_path.write_text("not-a-valid-fen\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "engine rejected FEN: not-a-valid-fen"):
                uci_benchmark.run_benchmark(
                    engines=[("koi", [sys.executable, str(fake_engine)])],
                    corpus_path=corpus_path,
                    source_revision="abc1234",
                    hash_mb=16,
                    depth=1,
                    timeout_seconds=5,
                )

    def test_rejects_bad_paths_and_missing_second_engine_before_running_first(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            corpus_path = root / "one.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")
            out_dir = root / "out_dir"
            out_dir.mkdir()
            marker = root / "launched.txt"
            canary = root / "canary.py"
            canary.write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran', encoding='utf-8')\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "FEN corpus is not a file"):
                uci_benchmark.run_benchmark(
                    engines=[("koi", [sys.executable, str(canary)])],
                    corpus_path=out_dir,
                    source_revision="abc1234",
                )
            with self.assertRaisesRegex(FileNotFoundError, "engine executable not found"):
                uci_benchmark.run_benchmark(
                    engines=[
                        ("koi", [sys.executable, str(canary)]),
                        ("stockfish", [str(root / "missing-engine.exe")]),
                    ],
                    corpus_path=corpus_path,
                    source_revision="abc1234",
                )
            with self.assertRaisesRegex(ValueError, "output path is a directory"):
                uci_benchmark.run_benchmark(
                    engines=[("koi", [sys.executable, str(canary)])],
                    corpus_path=corpus_path,
                    source_revision="abc1234",
                    output_path=out_dir,
                )
            with self.assertRaisesRegex(ValueError, "must not overwrite FEN corpus"):
                uci_benchmark.run_benchmark(
                    engines=[("koi", [sys.executable, str(canary)])],
                    corpus_path=corpus_path,
                    source_revision="abc1234",
                    output_path=corpus_path,
                )
            self.assertFalse(marker.exists(), "first engine must never launch when upfront validation fails")
            self.assertEqual(corpus_path.read_text(encoding="utf-8"), "8/8/8/8/8/8/8/K6k w - - 0 1\n")

    @unittest.skipUnless(sys.platform == "win32", "CREATE_NO_WINDOW is Windows-only")
    def test_windows_engine_spawn_uses_create_no_window(self):
        import subprocess

        seen_flags: list[int] = []
        real_popen = subprocess.Popen

        def spy_popen(*args, **kwargs):
            seen_flags.append(int(kwargs.get("creationflags", 0)))
            return real_popen(*args, **kwargs)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            engine_path = root / "fake_uci_engine.py"
            engine_path.write_text(FAKE_ENGINE, encoding="utf-8")
            corpus_path = root / "one.fen"
            corpus_path.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n", encoding="utf-8")
            with mock.patch.object(uci_benchmark.subprocess, "Popen", side_effect=spy_popen):
                uci_benchmark.run_benchmark(
                    engines=[("koi", [sys.executable, str(engine_path)])],
                    corpus_path=corpus_path,
                    source_revision="abc1234",
                    hash_mb=16,
                    depth=1,
                    timeout_seconds=5,
                )
        self.assertTrue(seen_flags)
        for flags in seen_flags:
            self.assertTrue(flags & subprocess.CREATE_NO_WINDOW)


if __name__ == "__main__":
    unittest.main()
