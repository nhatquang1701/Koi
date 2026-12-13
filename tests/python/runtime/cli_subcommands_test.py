"""Cross-platform process tests for Koi CLI subcommands and diagnostics."""

from __future__ import annotations

import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401


def _resolve_engine() -> pathlib.Path:
    env_exe = os.environ.get("KOI_ENGINE_EXE")
    if env_exe:
        path = pathlib.Path(env_exe)
        if path.is_file():
            return path
    candidates = [
        ROOT / "build" / "release" / "koi.exe",
        ROOT / "build" / "windows-release" / "koi.exe",
        ROOT / "build" / "release" / "koi",
        ROOT / "build" / "linux-gcc-release" / "koi",
        ROOT / "build" / "macos-arm64-release" / "koi",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise unittest.SkipTest("No built koi executable found; set KOI_ENGINE_EXE")


def _resolve_tool(env_name: str, binary_stem: str, engine: pathlib.Path) -> pathlib.Path:
    env_exe = os.environ.get(env_name)
    if env_exe:
        path = pathlib.Path(env_exe)
        if path.is_file():
            return path
    suffix = engine.suffix
    sibling = engine.parent / f"{binary_stem}{suffix}"
    if sibling.is_file():
        return sibling
    raise unittest.SkipTest(f"No built {binary_stem} executable found; set {env_name}")


class CliSubcommandsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = _resolve_engine()

    def _run(
        self,
        args: list[str],
        *,
        disable_nnue: bool = False,
        extra_env: dict[str, str] | None = None,
        cwd: pathlib.Path | None = None,
        timeout: float = 30.0,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        if disable_nnue:
            env.pop("KOI_NNUE_PATH", None)
            env.pop("KOI_EVALUATOR", None)
            env["KOI_NNUE_AUTODETECT"] = "0"
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [str(self.engine), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            timeout=timeout,
            check=False,
        )

    def test_version_help_and_engine_json(self) -> None:
        for flag in ("version", "--version", "-v"):
            proc = self._run([flag], disable_nnue=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(proc.stdout.startswith("Koi "), proc.stdout)

        for flag in ("help", "--help", "-h"):
            proc = self._run([flag], disable_nnue=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Usage: koi", proc.stdout)
            self.assertIn("eval, --eval [fen]", proc.stdout)
            self.assertIn("history [fen]", proc.stdout)
            self.assertIn("perft <depth|--suite> [fen]", proc.stdout)

        proc = self._run(["--engine-json"], disable_nnue=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["name"], "Koi")
        self.assertTrue(payload["version"])
        self.assertEqual(
            {entry["name"]: entry["value"] for entry in payload["settings"]},
            {"Threads": 1, "Hash": 512},
        )

        expected_threads = min(2, os.cpu_count() or 1)
        for args, expected_hash in (
            (["--threads", str(expected_threads), "--hash", "256", "--engine-json"], 256),
            (["--engine-json", "--hash=128", f"--threads={expected_threads}"], 128),
        ):
            custom = self._run(args, disable_nnue=True)
            self.assertEqual(custom.returncode, 0, custom.stderr)
            custom_payload = json.loads(custom.stdout)
            self.assertEqual(
                {entry["name"]: entry["value"] for entry in custom_payload["settings"]},
                {"Threads": expected_threads, "Hash": expected_hash},
            )

        bad_json = self._run(["--engine-json", "--hash", "0"], disable_nnue=True)
        self.assertEqual(bad_json.returncode, 2, bad_json.stdout)
        self.assertIn("invalid hash", bad_json.stderr)

    def test_compiler_and_perft_boot_without_network(self) -> None:
        comp = self._run(["compiler"], disable_nnue=True)
        self.assertEqual(comp.returncode, 0, comp.stderr)
        self.assertIn("C++ standard   : C++26", comp.stdout)
        self.assertIn("SIMD / ISA     :", comp.stdout)

        perft3 = self._run(["perft", "3"], disable_nnue=True)
        self.assertEqual(perft3.returncode, 0, perft3.stderr)
        self.assertIn("Nodes searched: 8902", perft3.stdout)

        kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
        quoted = self._run(["perft", "2", kiwipete], disable_nnue=True)
        self.assertEqual(quoted.returncode, 0, quoted.stderr)
        self.assertIn("Nodes searched: 2039", quoted.stdout)

        unquoted = self._run(["perft", "2", *kiwipete.split()], disable_nnue=True)
        self.assertEqual(unquoted.returncode, 0, unquoted.stderr)
        self.assertIn("Nodes searched: 2039", unquoted.stdout)

    def test_display_key_and_moves_subcommands_without_network(self) -> None:
        disp = self._run(["d"], disable_nnue=True)
        self.assertEqual(disp.returncode, 0, disp.stderr)
        self.assertIn("Moves : 20", disp.stdout)
        self.assertIn("State : ongoing", disp.stdout)

        mate_disp = self._run(["d", "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"], disable_nnue=True)
        self.assertEqual(mate_disp.returncode, 0, mate_disp.stderr)
        self.assertIn("Moves : 0", mate_disp.stdout)
        self.assertIn("State : checkmate (white wins)", mate_disp.stdout)

        kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
        disp_unquoted = self._run(["d", *kiwipete.split()], disable_nnue=True)
        self.assertEqual(disp_unquoted.returncode, 0, disp_unquoted.stderr)
        self.assertIn(kiwipete, disp_unquoted.stdout)
        self.assertIn("Moves : 48", disp_unquoted.stdout)

        key_out = self._run(["key"], disable_nnue=True)
        self.assertEqual(key_out.returncode, 0, key_out.stderr)
        self.assertIn("Position key :", key_out.stdout)
        self.assertIn("Pawn key     :", key_out.stdout)
        self.assertIn("Polyglot key :", key_out.stdout)

        moves_out = self._run(["moves"], disable_nnue=True)
        self.assertEqual(moves_out.returncode, 0, moves_out.stderr)
        self.assertIn("Legal moves (20): a2a3 ", moves_out.stdout)

        moves_san = self._run(["moves", "--san"], disable_nnue=True)
        self.assertEqual(moves_san.returncode, 0, moves_san.stderr)
        self.assertEqual(
            moves_san.stdout.strip(),
            "Legal moves (20): Na3 Nc3 Nf3 Nh3 a3 a4 b3 b4 c3 c4 d3 d4 e3 e4 f3 f4 g3 g4 h3 h4",
        )

        moves_san_alias = self._run(["moves", "san"], disable_nnue=True)
        self.assertEqual(moves_san_alias.returncode, 0, moves_san_alias.stderr)
        self.assertEqual(moves_san_alias.stdout, moves_san.stdout)

        mate_moves_san = self._run(
            ["moves", "--san", "moves", "f3", "e5", "g4", "Qh4#"],
            disable_nnue=True,
        )
        self.assertEqual(mate_moves_san.returncode, 0, mate_moves_san.stderr)
        self.assertEqual(mate_moves_san.stdout.strip(), "Legal moves (0): (none)")

        interactive_san_hist = self._run(
            ["--hce", "-c", "moves san", "-c", "makemove e4 e5 Nf3", "-c", "history"],
            disable_nnue=True,
        )
        self.assertEqual(interactive_san_hist.returncode, 0, interactive_san_hist.stderr)
        self.assertEqual(interactive_san_hist.stderr, "")
        self.assertIn("Legal moves (20): Na3 Nc3 Nf3 Nh3 ", interactive_san_hist.stdout)
        self.assertIn("1. e4 e5 2. Nf3", interactive_san_hist.stdout)

        mate_moves = self._run(["moves", "8/8/8/8/8/6K1/5Q2/7k b - - 0 1"], disable_nnue=True)
        self.assertEqual(mate_moves.returncode, 0, mate_moves.stderr)
        self.assertEqual(mate_moves.stdout.strip(), "Legal moves (0): (none)")

        for cmd in ("d", "fen", "key", "moves", "flip"):
            bad = self._run([cmd, "bad fen"], disable_nnue=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("invalid FEN", bad.stderr)

    def test_fen_flip_and_see_subcommands_without_network(self) -> None:
        fen_start = self._run(["fen"], disable_nnue=True)
        self.assertEqual(fen_start.returncode, 0, fen_start.stderr)
        self.assertEqual(
            fen_start.stdout.strip(),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        )

        fen_moves = self._run(["fen", "moves", "e2e4", "e7e5"], disable_nnue=True)
        self.assertEqual(fen_moves.returncode, 0, fen_moves.stderr)
        self.assertEqual(
            fen_moves.stdout.strip(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        )

        flip_start = self._run(["flip"], disable_nnue=True)
        self.assertEqual(flip_start.returncode, 0, flip_start.stderr)
        self.assertEqual(
            flip_start.stdout.strip(),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        )

        flip_ep = self._run(
            ["flip", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"],
            disable_nnue=True,
        )
        self.assertEqual(flip_ep.returncode, 0, flip_ep.stderr)
        self.assertEqual(
            flip_ep.stdout.strip(),
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
        )

        flip_check = self._run(["flip", "4k3/8/8/8/8/8/4R3/4K3 b - - 0 1"], disable_nnue=True)
        self.assertEqual(flip_check.returncode, 2)
        self.assertIn("flip rejected", flip_check.stderr)

        see_quiet = self._run(["see", "e2e4"], disable_nnue=True)
        self.assertEqual(see_quiet.returncode, 0, see_quiet.stderr)
        self.assertEqual(see_quiet.stdout.strip(), "SEE e2e4 : +0 cp")

        see_fen = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1"
        see_cap = self._run(["see", "e4d5", see_fen], disable_nnue=True)
        self.assertEqual(see_cap.returncode, 0, see_cap.stderr)
        self.assertEqual(see_cap.stdout.strip(), "SEE e4d5 : +100 cp")

        see_unquoted = self._run(["see", "e4d5", *see_fen.split()], disable_nnue=True)
        self.assertEqual(see_unquoted.returncode, 0, see_unquoted.stderr)
        self.assertEqual(see_unquoted.stdout.strip(), "SEE e4d5 : +100 cp")

        see_missing = self._run(["see"], disable_nnue=True)
        self.assertEqual(see_missing.returncode, 2)

        see_illegal = self._run(["see", "e1e8"], disable_nnue=True)
        self.assertEqual(see_illegal.returncode, 2)
        self.assertIn("illegal move", see_illegal.stderr)

        see_bad_fen = self._run(["see", "e2e4", "bad fen"], disable_nnue=True)
        self.assertEqual(see_bad_fen.returncode, 2)
        self.assertIn("invalid FEN", see_bad_fen.stderr)

        d_moves = self._run(["d", "moves", "e2e4", "e7e5"], disable_nnue=True)
        self.assertEqual(d_moves.returncode, 0, d_moves.stderr)
        self.assertIn(
            "Fen   : rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            d_moves.stdout,
        )

        d_double_check = self._run(
            ["d", "4k3/8/5N2/1B6/8/8/8/4K3 b - - 0 1"],
            disable_nnue=True,
        )
        self.assertEqual(d_double_check.returncode, 0, d_double_check.stderr)
        self.assertIn("Check : yes (b5 f6)", d_double_check.stdout)

        perft_moves = self._run(["perft", "1", "moves", "e2e4"], disable_nnue=True)
        self.assertEqual(perft_moves.returncode, 0, perft_moves.stderr)
        self.assertIn("Nodes searched: 20", perft_moves.stdout)

        bad_moves = self._run(["d", "moves", "e2e5"], disable_nnue=True)
        self.assertEqual(bad_moves.returncode, 2, bad_moves.stdout)
        self.assertIn("illegal move", bad_moves.stderr)

        d_san_moves = self._run(["d", "moves", "e4", "e5", "Nf3"], disable_nnue=True)
        self.assertEqual(d_san_moves.returncode, 0, d_san_moves.stderr)
        self.assertIn(
            "Fen   : rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
            d_san_moves.stdout,
        )

        see_san = self._run(
            ["see", "exd5", "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"],
            disable_nnue=True,
        )
        self.assertEqual(see_san.returncode, 0, see_san.stderr)
        self.assertEqual(see_san.stdout.strip(), "SEE e4d5 : +0 cp")

    def test_pgn_and_history_subcommands_without_network(self) -> None:
        pgn_open = self._run(["pgn", "moves", "e2e4", "e7e5", "g1f3"], disable_nnue=True)
        self.assertEqual(pgn_open.returncode, 0, pgn_open.stderr)
        self.assertIn('[Event "Koi Session"]', pgn_open.stdout)
        self.assertIn('[Result "*"]', pgn_open.stdout)
        self.assertIn("1. e4 e5 2. Nf3 *", pgn_open.stdout)

        pgn_mate = self._run(["pgn", "moves", "f3", "e5", "g4", "Qh4#"], disable_nnue=True)
        self.assertEqual(pgn_mate.returncode, 0, pgn_mate.stderr)
        self.assertIn('[Result "0-1"]', pgn_mate.stdout)
        self.assertIn("1. f3 e5 2. g4 Qh4# 0-1", pgn_mate.stdout)

        pgn_custom = self._run(
            ["pgn", "4k3/4p3/8/8/8/8/4P3/4K3 b - - 0 5 moves e5 e4"],
            disable_nnue=True,
        )
        self.assertEqual(pgn_custom.returncode, 0, pgn_custom.stderr)
        self.assertIn('[SetUp "1"]', pgn_custom.stdout)
        self.assertIn('[FEN "4k3/4p3/8/8/8/8/4P3/4K3 b - - 0 5"]', pgn_custom.stdout)
        self.assertIn("5... e5 6. e4 *", pgn_custom.stdout)

        pgn_bad_fen = self._run(["pgn", "bad fen"], disable_nnue=True)
        self.assertEqual(pgn_bad_fen.returncode, 2)
        self.assertIn("invalid FEN", pgn_bad_fen.stderr)

        history_start = self._run(["history"], disable_nnue=True)
        self.assertEqual(history_start.returncode, 0, history_start.stderr)
        self.assertIn("Origin  : startpos", history_start.stdout)
        self.assertIn("Plies   : 0", history_start.stdout)
        self.assertIn("Moves   : (none)", history_start.stdout)
        self.assertIn("SAN     : (none)", history_start.stdout)

        history_moves = self._run(["history", "moves", "e4", "e5", "Nf3"], disable_nnue=True)
        self.assertEqual(history_moves.returncode, 0, history_moves.stderr)
        self.assertIn("Plies   : 3", history_moves.stdout)
        self.assertIn("Moves   : e2e4 e7e5 g1f3", history_moves.stdout)
        self.assertIn("SAN     : 1. e4 e5 2. Nf3", history_moves.stdout)
        self.assertIn("Command : position startpos moves e2e4 e7e5 g1f3", history_moves.stdout)

        history_fen4 = self._run(
            ["history", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "moves", "O-O"],
            disable_nnue=True,
        )
        self.assertEqual(history_fen4.returncode, 0, history_fen4.stderr)
        self.assertIn("Origin  : r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", history_fen4.stdout)
        self.assertIn("Moves   : e1g1", history_fen4.stdout)
        self.assertIn("SAN     : 1. O-O", history_fen4.stdout)

        history_bad_fen = self._run(["history", "bad fen"], disable_nnue=True)
        self.assertEqual(history_bad_fen.returncode, 2)
        self.assertIn("invalid FEN", history_bad_fen.stderr)

    def test_epd_and_perft_suite_subcommands_without_network(self) -> None:
        fen_4field = self._run(["fen", "6k1/5ppp/8/8/8/8/8/3R2K1 w - -"], disable_nnue=True)
        self.assertEqual(fen_4field.returncode, 0, fen_4field.stderr)
        self.assertEqual(fen_4field.stdout.strip(), "6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1")

        epd_4field = self._run(["epd", "6k1/5ppp/8/8/8/8/8/3R2K1 w - -"], disable_nnue=True)
        self.assertEqual(epd_4field.returncode, 0, epd_4field.stderr)
        self.assertEqual(epd_4field.stdout.strip(), "6k1/5ppp/8/8/8/8/8/3R2K1 w - - hmvc 0; fmvn 1;")

        engine_perft_suite = self._run(["perft", "--suite"], disable_nnue=True, timeout=60)
        self.assertEqual(engine_perft_suite.returncode, 0, engine_perft_suite.stderr)
        self.assertEqual(engine_perft_suite.stderr, "")
        self.assertIn("PASS startpos depth 4 nodes 197281", engine_perft_suite.stdout)
        self.assertIn("PASS position-6 depth 4 nodes 3894594", engine_perft_suite.stdout)
        self.assertIn("suite 6/6 passed | nodes 10746536 |", engine_perft_suite.stdout)

        bad_engine_suite = self._run(["perft", "--suite", "startpos"], disable_nnue=True)
        self.assertEqual(bad_engine_suite.returncode, 2)
        self.assertIn("does not accept", bad_engine_suite.stderr)

        epd_start = self._run(["epd"], disable_nnue=True)
        self.assertEqual(epd_start.returncode, 0, epd_start.stderr)
        self.assertEqual(
            epd_start.stdout.strip(),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - hmvc 0; fmvn 1;",
        )

        epd_moves = self._run(["epd", "moves", "e4", "e5", "Nf3"], disable_nnue=True)
        self.assertEqual(epd_moves.returncode, 0, epd_moves.stderr)
        self.assertEqual(
            epd_moves.stdout.strip(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - hmvc 1; fmvn 2;",
        )

        epd_interactive = self._run(
            ["--hce", "-c", "position startpos moves e2e4 e7e5 g1f3", "-c", "epd"],
            disable_nnue=True,
        )
        self.assertEqual(epd_interactive.returncode, 0, epd_interactive.stderr)
        self.assertEqual(epd_interactive.stderr, "")
        self.assertEqual(
            epd_interactive.stdout.strip(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - hmvc 1; fmvn 2;",
        )

        with tempfile.TemporaryDirectory() as epd_tmp:
            roundtrip_epd = pathlib.Path(epd_tmp) / "roundtrip.epd"
            roundtrip_epd.write_text(epd_moves.stdout, encoding="utf-8")
            roundtrip_json = pathlib.Path(epd_tmp) / "roundtrip.json"
            bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)
            roundtrip_bench = subprocess.run(
                [
                    str(bench_exe),
                    "--hce",
                    "--epd",
                    str(roundtrip_epd),
                    "--depth",
                    "1",
                    "--profile-json",
                    str(roundtrip_json),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(roundtrip_bench.returncode, 0, roundtrip_bench.stderr)
            roundtrip_data = json.loads(roundtrip_json.read_text(encoding="utf-8"))
            self.assertEqual(
                roundtrip_data["positions"][0]["fen"],
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
            )

    def test_invalid_perft_and_unknown_options(self) -> None:
        bad_depth = self._run(["perft", "99"], disable_nnue=True)
        self.assertEqual(bad_depth.returncode, 2)
        self.assertIn("invalid perft depth", bad_depth.stderr)

        bad_fen = self._run(["perft", "1", "bad fen"], disable_nnue=True)
        self.assertEqual(bad_fen.returncode, 2)
        self.assertIn("invalid FEN", bad_fen.stderr)

        unknown = self._run(["--definitely-unknown-flag"], disable_nnue=True)
        self.assertEqual(unknown.returncode, 2)
        self.assertIn("unknown option", unknown.stderr)

    def test_eval_and_bench_subcommands(self) -> None:
        extra = None
        if not os.environ.get("KOI_NNUE_PATH"):
            default_net = next(
                (
                    candidate
                    for candidate in (
                        ROOT / "artifacts" / "networks" / "koi-v11-hm10-h256-l16-l216-selfplay-7m-sf19.nnue",
                        ROOT / "artifacts" / "networks" / "koi-v11-hm10-h256-l16-l216-selfplay-sf19.nnue",
                        ROOT / "artifacts" / "networks" / "koi-v11-hm10-h256-l16-l216-70m-sf19.nnue",
                        ROOT / "artifacts" / "networks" / "koi-v10-hm10-h256-l16-res-58m-sf19.nnue",
                        ROOT / "artifacts" / "networks" / "koi-v9-hm10-h256-official.nnue",
                    )
                    if candidate.is_file()
                ),
                None,
            )
            if default_net is not None:
                extra = {"KOI_NNUE_PATH": str(default_net)}
            else:
                extra = {"KOI_EVALUATOR": "hce"}

        for args in (
            ["eval"],
            ["eval", "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1"],
        ):
            proc = self._run(args, extra_env=extra)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for label in (
                "Evaluator      :",
                "Side to move   :",
                "White relative :",
                "WDL (stm)      :",
                "Game phase     :",
            ):
                self.assertIn(label, proc.stdout)
            if extra != {"KOI_EVALUATOR": "hce"}:
                for nnue_label in (
                    "Network SHA256 :",
                    "Output bucket  :",
                    "Quantization   :",
                ):
                    self.assertIn(nnue_label, proc.stdout)

        bad_eval = self._run(["eval", "bad fen"], extra_env=extra)
        self.assertEqual(bad_eval.returncode, 2)
        self.assertIn("invalid FEN", bad_eval.stderr)

        cli_opts = self._run(["--hce", "--protocol", "xboard", "options"], disable_nnue=True)
        self.assertEqual(cli_opts.returncode, 0, cli_opts.stderr)
        self.assertEqual(cli_opts.stderr, "")
        self.assertIn("Protocol        : xboard", cli_opts.stdout)
        self.assertIn("Evaluator       : HCE", cli_opts.stdout)
        self.assertIn("Hash            : 512 MB", cli_opts.stdout)

        hce_eval = self._run(["eval"], extra_env={"KOI_EVALUATOR": "hce"})
        self.assertEqual(hce_eval.returncode, 0, hce_eval.stderr)
        self.assertIn("HCE (classical tapered)", hce_eval.stdout)
        self.assertIn("Total (White)", hce_eval.stdout)

        bench = self._run(["bench", "3", "8", "1"], extra_env=extra)
        self.assertEqual(bench.returncode, 0, bench.stderr)
        self.assertIn("Total time (ms) :", bench.stdout)
        self.assertIn("Nodes searched  :", bench.stdout)
        self.assertIn("Nodes/second    :", bench.stdout)

        speedtest = self._run(["--hce", "speedtest", "1", "8", "1"], disable_nnue=True)
        self.assertEqual(speedtest.returncode, 0, speedtest.stderr)
        self.assertEqual(speedtest.stderr, "")
        self.assertIn("Threads         : 1", speedtest.stdout)
        self.assertIn("Hash (MB)       : 8", speedtest.stdout)
        self.assertIn("Total time (ms) :", speedtest.stdout)
        self.assertIn("Nodes searched  :", speedtest.stdout)
        self.assertIn("Nodes/second    :", speedtest.stdout)

        speedtest_hash_flag = self._run(["--hce", "--hash", "24", "speedtest", "1"], disable_nnue=True)
        self.assertEqual(speedtest_hash_flag.returncode, 0, speedtest_hash_flag.stderr)
        self.assertEqual(speedtest_hash_flag.stderr, "")
        self.assertIn("Hash (MB)       : 24", speedtest_hash_flag.stdout)

        speedtest_pos_wins = self._run(
            ["--hce", "--hash", "64", "speedtest", "1", "16", "1"], disable_nnue=True
        )
        self.assertEqual(speedtest_pos_wins.returncode, 0, speedtest_pos_wins.stderr)
        self.assertEqual(speedtest_pos_wins.stderr, "")
        self.assertIn("Hash (MB)       : 16", speedtest_pos_wins.stdout)

        bad_speedtest = self._run(["--hce", "speedtest", "0"], disable_nnue=True)
        self.assertEqual(bad_speedtest.returncode, 2, bad_speedtest.stdout)
        self.assertIn("invalid speedtest threads", bad_speedtest.stderr)

    def test_hce_and_nnue_cli_flags(self) -> None:
        hce_eval = self._run(["--hce", "eval"], disable_nnue=True)
        self.assertEqual(hce_eval.returncode, 0, hce_eval.stderr)
        self.assertIn("HCE (classical tapered)", hce_eval.stdout)
        self.assertIn("Total (White)", hce_eval.stdout)

        hce_eval_moves = self._run(
            ["--hce", "eval", "startpos", "moves", "e2e4", "e7e5"],
            disable_nnue=True,
        )
        self.assertEqual(hce_eval_moves.returncode, 0, hce_eval_moves.stderr)
        self.assertIn("HCE (classical tapered)", hce_eval_moves.stdout)

        hce_bench = self._run(["--hce", "bench", "2", "8", "1"], disable_nnue=True)
        self.assertEqual(hce_bench.returncode, 0, hce_bench.stderr)
        self.assertIn("Nodes searched  :", hce_bench.stdout)

        nnue_path = os.environ.get("KOI_NNUE_PATH")
        if not nnue_path or not pathlib.Path(nnue_path).is_file():
            for candidate in (
                self.engine.parent / "koi.nnue",
                self.engine.parent / "nnue" / "koi.nnue",
                ROOT / "artifacts" / "networks" / "koi-v11-hm10-h256-l16-l216-selfplay-7m-sf19.nnue",
                ROOT / "artifacts" / "networks" / "koi-v11-hm10-h256-l16-l216-selfplay-sf19.nnue",
                ROOT / "artifacts" / "networks" / "koi-v11-hm10-h256-l16-l216-70m-sf19.nnue",
                ROOT / "artifacts" / "networks" / "koi-v10-hm10-h256-l16-res-58m-sf19.nnue",
                ROOT / "artifacts" / "networks" / "koi-v9-hm10-h256-official.nnue",
            ):
                if candidate.is_file():
                    nnue_path = str(candidate)
                    break
        self.assertTrue(
            nnue_path and pathlib.Path(nnue_path).is_file(),
            "Expected an NNUE network fixture for --nnue test",
        )
        nnue_eval = self._run(
            ["--nnue", str(nnue_path), "eval"],
            disable_nnue=True,
            extra_env={"KOI_EVALUATOR": "hce"},
        )
        self.assertEqual(nnue_eval.returncode, 0, nnue_eval.stderr)
        self.assertIn("Evaluator      : NNUE", nnue_eval.stdout)
        self.assertIn("Network SHA256 :", nnue_eval.stdout)

        nnue_info = self._run(["nnue", str(nnue_path)], disable_nnue=True)
        self.assertEqual(nnue_info.returncode, 0, nnue_info.stderr)
        self.assertEqual(nnue_info.stderr, "")
        for expected_field in (
            "Format version : v",
            "Feature set    :",
            "Architecture   :",
            "Payload SHA256 :",
            "Status         : valid (checksum verified)",
        ):
            self.assertIn(expected_field, nnue_info.stdout)

        with tempfile.TemporaryDirectory() as tmp_dir:
            corrupt = pathlib.Path(tmp_dir) / "corrupt.nnue"
            corrupt.write_bytes(b"not-a-net")
            bad_nnue_info = self._run(["nnue", str(corrupt)], disable_nnue=True)
            self.assertEqual(bad_nnue_info.returncode, 2, bad_nnue_info.stdout)
            self.assertIn("invalid NNUE network", bad_nnue_info.stderr)

        conflict = self._run(["--hce", "--nnue", str(nnue_path), "eval"], disable_nnue=True)
        self.assertEqual(conflict.returncode, 2)
        self.assertIn("cannot be combined", conflict.stderr)

        missing_nnue = self._run(["--nnue"], disable_nnue=True)
        self.assertEqual(missing_nnue.returncode, 2)
        self.assertIn("missing path for --nnue", missing_nnue.stderr)

    def test_book_and_tb_cli_subcommands_without_network(self) -> None:
        key_proc = self._run(["key"], disable_nnue=True)
        self.assertEqual(key_proc.returncode, 0, key_proc.stderr)
        polyglot_key = None
        for line in key_proc.stdout.splitlines():
            if line.startswith("Polyglot key : "):
                polyglot_key = int(line.split(":", 1)[1].strip(), 16)
                break
        self.assertIsNotNone(polyglot_key, key_proc.stdout)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = pathlib.Path(tmp_dir)
            book_file = tmp_path / "book.bin"
            # Polyglot move encoding: (from << 6) | to; e2=12, e4=28.
            book_file.write_bytes(struct.pack(">QHHI", polyglot_key, (12 << 6) | 28, 100, 0))
            book_ok = self._run(["--book", str(book_file), "book"], disable_nnue=True)
            self.assertEqual(book_ok.returncode, 0, book_ok.stderr)
            self.assertIn("Opening book : book.bin", book_ok.stdout)
            self.assertIn("e2e4  weight=100 (100.0%)", book_ok.stdout)

            # Relative CWD paths must resolve against the working directory rather
            # than silently failing when OpeningBook prepends the engine directory.
            book_rel = self._run(["--book", "book.bin", "book"], disable_nnue=True, cwd=tmp_path)
            self.assertEqual(book_rel.returncode, 0, book_rel.stderr)
            self.assertIn("Opening book : book.bin", book_rel.stdout)
            self.assertIn("e2e4  weight=100 (100.0%)", book_rel.stdout)

            missing_book = self._run(["--book", str(tmp_path / "missing.bin"), "book"], disable_nnue=True)
            self.assertEqual(missing_book.returncode, 0, missing_book.stderr)
            self.assertEqual(missing_book.stdout.strip(), "Opening book : unavailable")

            tb_empty = self._run(["--syzygy", str(tmp_path), "tb"], disable_nnue=True)
            self.assertEqual(tb_empty.returncode, 0, tb_empty.stderr)
            self.assertEqual(tb_empty.stdout.strip(), "Syzygy : unavailable")

            tb_empty_dir = tmp_path / "tb_empty"
            tb_valid_dir = tmp_path / "tb_valid"
            tb_corrupt_dir = tmp_path / "tb_corrupt"
            tb_empty_dir.mkdir()
            tb_valid_dir.mkdir()
            tb_corrupt_dir.mkdir()
            (tb_valid_dir / "KQvK.rtbw").write_bytes(b"\x71\xe8\x23\x5d\x01" + b"\x00" * 267)
            (tb_corrupt_dir / "KQvK.rtbw").write_bytes(b"\x00" * 80)

            tb_list_ok = self._run(
                ["--syzygy", f"{tb_empty_dir}{os.pathsep}{tb_valid_dir}", "tb"],
                disable_nnue=True,
            )
            self.assertEqual(tb_list_ok.returncode, 0, tb_list_ok.stderr)
            self.assertIn("Syzygy : loaded (max 3 pieces;", tb_list_ok.stdout)

            tb_rel = self._run(["--syzygy", "tb_valid", "tb"], disable_nnue=True, cwd=tmp_path)
            self.assertEqual(tb_rel.returncode, 0, tb_rel.stderr)
            self.assertIn("Syzygy : loaded (max 3 pieces;", tb_rel.stdout)

            tb_list_corrupt = self._run(
                ["--syzygy", f"{tb_valid_dir}{os.pathsep}{tb_corrupt_dir}", "tb"],
                disable_nnue=True,
            )
            self.assertEqual(tb_list_corrupt.returncode, 0, tb_list_corrupt.stderr)
            self.assertEqual(tb_list_corrupt.stdout.strip(), "Syzygy : unavailable")

            book_opts = self._run(["--hce", "--book", str(book_file), "options"], disable_nnue=True)
            self.assertEqual(book_opts.returncode, 0, book_opts.stderr)
            self.assertEqual(book_opts.stderr, "")
            self.assertIn("OwnBook         : true (explicit: true, available: true,", book_opts.stdout)
            self.assertIn("book.bin", book_opts.stdout)

            book_batch = self._run(["--hce", "--book", str(book_file), "-c", "book"], disable_nnue=True)
            self.assertEqual(book_batch.returncode, 0, book_batch.stderr)
            self.assertEqual(book_batch.stderr, "")
            self.assertIn("Opening book : book.bin", book_batch.stdout)
            self.assertIn("e2e4  weight=100 (100.0%)", book_batch.stdout)

            syz_opts = self._run(["--hce", "--syzygy", str(tmp_path), "options"], disable_nnue=True)
            self.assertEqual(syz_opts.returncode, 0, syz_opts.stderr)
            self.assertEqual(syz_opts.stderr, "")
            self.assertIn(f"SyzygyPath      : {tmp_path}", syz_opts.stdout)
            self.assertNotIn("info string", syz_opts.stdout)

        for cmd in ("book", "tb"):
            bad_fen = self._run([cmd, "bad fen"], disable_nnue=True)
            self.assertEqual(bad_fen.returncode, 2)
            self.assertIn("invalid FEN", bad_fen.stderr)

        for flag in ("--book", "--syzygy"):
            missing = self._run([flag], disable_nnue=True)
            self.assertEqual(missing.returncode, 2)
            self.assertIn("missing path", missing.stderr)

    def test_inline_cmd_batch_execution(self) -> None:
        handshake = self._run(["--hce", "-c", "uci", "-c", "isready"], disable_nnue=True)
        self.assertEqual(handshake.returncode, 0, handshake.stderr)
        self.assertEqual(handshake.stderr, "")
        self.assertIn("id name Koi ", handshake.stdout)
        self.assertIn("uciok", handshake.stdout)
        self.assertIn("readyok", handshake.stdout)

        search = self._run(
            ["--hce", "-c", "position startpos moves e2e4 e7e5", "-c", "go depth 3"],
            disable_nnue=True,
        )
        self.assertEqual(search.returncode, 0, search.stderr)
        self.assertEqual(search.stderr, "")
        self.assertIn("info depth 3", search.stdout)
        self.assertIn("bestmove ", search.stdout)

        nnue_path = os.environ.get("KOI_NNUE_PATH")
        if not nnue_path or not pathlib.Path(nnue_path).is_file():
            for candidate in (
                self.engine.parent / "koi.nnue",
                self.engine.parent / "nnue" / "koi.nnue",
                ROOT / "artifacts" / "networks" / "koi-v11-hm10-h256-l16-l216-selfplay-7m-sf19.nnue",
                ROOT / "artifacts" / "networks" / "koi-v11-hm10-h256-l16-l216-selfplay-sf19.nnue",
                ROOT / "artifacts" / "networks" / "koi-v11-hm10-h256-l16-l216-70m-sf19.nnue",
                ROOT / "artifacts" / "networks" / "koi-v10-hm10-h256-l16-res-58m-sf19.nnue",
                ROOT / "artifacts" / "networks" / "koi-v9-hm10-h256-official.nnue",
            ):
                if candidate.is_file():
                    nnue_path = str(candidate)
                    break
        self.assertTrue(
            nnue_path and pathlib.Path(nnue_path).is_file(),
            "Expected an NNUE network fixture for --cmd NNUE test",
        )
        nnue_eval = self._run(
            ["--nnue", str(nnue_path), "--cmd=position startpos", "--cmd=eval", "--cmd=nnue", "--cmd=options"],
            disable_nnue=True,
            extra_env={"KOI_EVALUATOR": "hce"},
        )
        self.assertEqual(nnue_eval.returncode, 0, nnue_eval.stderr)
        self.assertEqual(nnue_eval.stderr, "")
        nnue_name = pathlib.Path(nnue_path).name
        self.assertIn("Evaluator      : NNUE", nnue_eval.stdout)
        self.assertIn("Network SHA256 :", nnue_eval.stdout)
        self.assertIn(f"NNUE file      : {nnue_name}", nnue_eval.stdout)
        self.assertIn("Format version : v", nnue_eval.stdout)
        self.assertIn("Payload SHA256 :", nnue_eval.stdout)
        self.assertIn("Status         : valid (checksum verified)", nnue_eval.stdout)
        self.assertIn(f"EvalFile        : {nnue_name} (boot)", nnue_eval.stdout)

        hce_nnue = self._run(["--hce", "-c", "nnue"], disable_nnue=True)
        self.assertEqual(hce_nnue.returncode, 0, hce_nnue.stderr)
        self.assertEqual(hce_nnue.stderr, "")
        self.assertIn("NNUE : inactive (EvalMode=hce)", hce_nnue.stdout)

    def test_inline_cmd_session_moves_and_pgn(self) -> None:
        makemove_undo = self._run(
            [
                "--hce",
                "-c",
                "makemove e2e4 e7e5",
                "-c",
                "history",
                "-c",
                "fen",
                "-c",
                "undo",
                "-c",
                "fen",
            ],
            disable_nnue=True,
        )
        self.assertEqual(makemove_undo.returncode, 0, makemove_undo.stderr)
        self.assertEqual(makemove_undo.stderr, "")
        self.assertIn("Origin  : startpos", makemove_undo.stdout)
        self.assertIn("Plies   : 2", makemove_undo.stdout)
        self.assertIn("Moves   : e2e4 e7e5", makemove_undo.stdout)
        self.assertIn("SAN     : 1. e4 e5", makemove_undo.stdout)
        self.assertIn("Command : position startpos moves e2e4 e7e5", makemove_undo.stdout)
        self.assertIn(
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            makemove_undo.stdout,
        )
        self.assertIn(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            makemove_undo.stdout,
        )

        makemove_san = self._run(
            ["--hce", "-c", "makemove e4 e5 Nf3", "-c", "history"],
            disable_nnue=True,
        )
        self.assertEqual(makemove_san.returncode, 0, makemove_san.stderr)
        self.assertEqual(makemove_san.stderr, "")
        self.assertIn("Moves   : e2e4 e7e5 g1f3", makemove_san.stdout)
        self.assertIn("SAN     : 1. e4 e5 2. Nf3", makemove_san.stdout)

        pgn_export = self._run(
            ["--hce", "-c", "makemove f3 e5 g4 Qh4#", "-c", "pgn"],
            disable_nnue=True,
        )
        self.assertEqual(pgn_export.returncode, 0, pgn_export.stderr)
        self.assertEqual(pgn_export.stderr, "")
        self.assertIn('[Event "Koi Session"]', pgn_export.stdout)
        self.assertIn('[Result "0-1"]', pgn_export.stdout)
        self.assertIn("1. f3 e5 2. g4 Qh4# 0-1", pgn_export.stdout)

        xboard = self._run(
            ["--protocol", "xboard", "--hce", "-c", "protover 2", "-c", "sd 2", "-c", "go"],
            disable_nnue=True,
        )
        self.assertEqual(xboard.returncode, 0, xboard.stderr)
        self.assertEqual(xboard.stderr, "")
        self.assertIn("feature ", xboard.stdout)
        self.assertIn("move ", xboard.stdout)

    def test_inline_cmd_options_perft_and_validation(self) -> None:
        live_options = self._run(
            [
                "--hce",
                "-c",
                "setoption name Hash value 32",
                "-c",
                "setoption name Contempt value 15",
                "-c",
                "options",
            ],
            disable_nnue=True,
        )
        self.assertEqual(live_options.returncode, 0, live_options.stderr)
        self.assertEqual(live_options.stderr, "")
        self.assertIn("Hash            : 32 MB", live_options.stdout)
        self.assertIn("Contempt        : 15 cp", live_options.stdout)
        self.assertIn("Evaluator       : HCE", live_options.stdout)

        perft_cmd = self._run(
            ["--hce", "-c", "perft suite", "-c", "perft 2 extra"],
            disable_nnue=True,
            timeout=60,
        )
        self.assertEqual(perft_cmd.returncode, 0, perft_cmd.stderr)
        self.assertEqual(perft_cmd.stderr, "")
        self.assertIn("PASS startpos depth 4 nodes 197281", perft_cmd.stdout)
        self.assertIn("suite 6/6 passed | nodes 10746536 |", perft_cmd.stdout)
        self.assertIn("info string perft ignored unexpected trailing argument 'extra'", perft_cmd.stdout)

        moves_san_cmd = self._run(["--hce", "-c", "moves --san"], disable_nnue=True)
        self.assertEqual(moves_san_cmd.returncode, 0, moves_san_cmd.stderr)
        self.assertEqual(moves_san_cmd.stderr, "")
        self.assertIn(
            "Legal moves (20): Na3 Nc3 Nf3 Nh3 a3 a4 b3 b4 c3 c4 d3 d4 e3 e4 f3 f4 g3 g4 h3 h4",
            moves_san_cmd.stdout,
        )

        cli_hash_threads = self._run(
            ["--hce", "--hash", "64", "--threads", "1", "options"],
            disable_nnue=True,
        )
        self.assertEqual(cli_hash_threads.returncode, 0, cli_hash_threads.stderr)
        self.assertEqual(cli_hash_threads.stderr, "")
        self.assertIn("Hash            : 64 MB", cli_hash_threads.stdout)
        self.assertIn("Threads         : 1", cli_hash_threads.stdout)

        inline_batch = self._run(
            ["--hce", "--hash=32", "--threads=1", "-c", "position startpos", "-c", "go depth 2"],
            disable_nnue=True,
        )
        self.assertEqual(inline_batch.returncode, 0, inline_batch.stderr)
        self.assertEqual(inline_batch.stderr, "")
        self.assertIn("bestmove ", inline_batch.stdout)

        for bad_args, expected_err in (
            (["-c"], "missing command for --cmd"),
            (["--cmd="], "missing command for --cmd"),
            (["--hce", "-c", "uci", "bench"], "cannot be combined"),
            (["--hash", "0"], "invalid hash"),
            (["--threads", "0"], "invalid threads"),
        ):
            bad = self._run(bad_args, disable_nnue=True)
            self.assertEqual(bad.returncode, 2, bad.stdout)
            self.assertIn(expected_err, bad.stderr)

    def test_koi_perft_cli_subcommands(self) -> None:
        perft_exe = _resolve_tool("KOI_PERFT_EXE", "koi-perft", self.engine)

        help_perft = subprocess.run([str(perft_exe), "--help"], capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
        self.assertEqual(help_perft.returncode, 0, help_perft.stderr)
        self.assertIn("usage: koi-perft", help_perft.stdout)

        perft_plain = subprocess.run([str(perft_exe), "3"], capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
        self.assertEqual(perft_plain.returncode, 0, perft_plain.stderr)
        self.assertEqual(perft_plain.stdout.strip(), "nodes 8902")

        kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
        perft_div = subprocess.run(
            [str(perft_exe), "--divide", "2", kiwipete],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(perft_div.returncode, 0, perft_div.stderr)
        self.assertIn("nodes 2039", perft_div.stdout)

        perft_unquoted = subprocess.run(
            [str(perft_exe), "--divide", "2", *kiwipete.split()],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(perft_unquoted.returncode, 0, perft_unquoted.stderr)
        self.assertIn("nodes 2039", perft_unquoted.stdout)

        bad_fen = subprocess.run([str(perft_exe), "1", "bad fen"], capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
        self.assertNotEqual(bad_fen.returncode, 0)
        self.assertIn("invalid FEN", bad_fen.stderr)

        perft_moves = subprocess.run([str(perft_exe), "1", "moves", "e2e4"], capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
        self.assertEqual(perft_moves.returncode, 0, perft_moves.stderr)
        self.assertEqual(perft_moves.stdout.strip(), "nodes 20")

        perft_san = subprocess.run([str(perft_exe), "1", "moves", "e4"], capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
        self.assertEqual(perft_san.returncode, 0, perft_san.stderr)
        self.assertEqual(perft_san.stdout.strip(), "nodes 20")

        perft_4field = subprocess.run(
            [str(perft_exe), "1", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(perft_4field.returncode, 0, perft_4field.stderr)
        self.assertEqual(perft_4field.stdout.strip(), "nodes 26")

        perft_suite = subprocess.run([str(perft_exe), "--suite"], capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
        self.assertEqual(perft_suite.returncode, 0, perft_suite.stderr)
        self.assertEqual(perft_suite.stderr, "")
        self.assertIn("PASS startpos depth 4 nodes 197281", perft_suite.stdout)
        self.assertIn("PASS position-6 depth 4 nodes 3894594", perft_suite.stdout)
        self.assertIn("suite 6/6 passed | nodes 10746536 |", perft_suite.stdout)

        for bad_suite_args in (["--suite", "--divide"], ["--suite", "2"]):
            bad_suite = subprocess.run(
                [str(perft_exe), *bad_suite_args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertNotEqual(bad_suite.returncode, 0, bad_suite.stdout)

        perft_suite_alias = subprocess.run(
            [str(perft_exe), "suite"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            check=False,
        )
        self.assertEqual(perft_suite_alias.returncode, 0, perft_suite_alias.stderr)
        self.assertEqual(perft_suite_alias.stderr, "")
        self.assertIn("suite 6/6 passed | nodes 10746536 |", perft_suite_alias.stdout)

        bad_perft_opt = subprocess.run(
            [str(perft_exe), "--bogus"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(bad_perft_opt.returncode, 2, bad_perft_opt.stdout)
        self.assertIn("unknown option", bad_perft_opt.stderr)

        neg_perft = subprocess.run(
            [str(perft_exe), "-1"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(neg_perft.returncode, 1, neg_perft.stdout)
        self.assertIn("non-negative integer", neg_perft.stderr)

    def test_koi_replay_cli_subcommands(self) -> None:
        replay_exe = _resolve_tool("KOI_REPLAY_EXE", "koi-replay", self.engine)

        help_replay = subprocess.run([str(replay_exe), "--help"], capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
        self.assertEqual(help_replay.returncode, 0, help_replay.stderr)
        self.assertIn("usage: koi-replay", help_replay.stdout)

        replay_ok = subprocess.run(
            [str(replay_exe), "startpos", "moves", "e2e4", "e7e5"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(replay_ok.returncode, 0, replay_ok.stderr)
        self.assertIn("legal 1", replay_ok.stdout)
        self.assertIn("termination ongoing", replay_ok.stdout)

        replay_san_pgn = subprocess.run(
            [str(replay_exe), "--pgn", "startpos", "moves", "e4", "e5", "Nf3", "Nc6", "Bb5"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(replay_san_pgn.returncode, 0, replay_san_pgn.stderr)
        self.assertEqual(replay_san_pgn.stderr, "")
        self.assertIn('[Event "Koi Session"]', replay_san_pgn.stdout)
        self.assertIn("1. e4 e5 2. Nf3 Nc6 3. Bb5 *", replay_san_pgn.stdout)

        replay_bad_pgn = subprocess.run(
            [str(replay_exe), "--pgn", "startpos", "moves", "e4", "Qh9"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(replay_bad_pgn.returncode, 2, replay_bad_pgn.stdout)
        self.assertIn("illegal move:", replay_bad_pgn.stderr)

    def test_koi_bench_cli_subcommands(self) -> None:
        bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)

        help_bench = subprocess.run([str(bench_exe), "--help"], capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
        self.assertEqual(help_bench.returncode, 0, help_bench.stderr)
        self.assertIn("usage: koi-bench", help_bench.stdout)

        with tempfile.TemporaryDirectory() as bench_tmp:
            bench_dir = pathlib.Path(bench_tmp)
            fen_file = bench_dir / "bench.fen"
            fen_file.write_text(
                "startpos | rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n",
                encoding="utf-8",
            )
            profile_json = bench_dir / "profile.json"
            bench_hash = subprocess.run(
                [
                    str(bench_exe),
                    "--hce",
                    "--hash",
                    "32",
                    "--depth",
                    "1",
                    "--fen-file",
                    str(fen_file),
                    "--profile-json",
                    str(profile_json),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(bench_hash.returncode, 0, bench_hash.stderr)
            self.assertEqual(bench_hash.stderr, "")
            profile = json.loads(profile_json.read_text(encoding="utf-8"))
            self.assertEqual(profile["hash_mb"], 32)
            self.assertEqual(profile["positions"][0]["hash_mb"], 32)

            profile_eq_json = bench_dir / "profile_eq.json"
            bench_eq = subprocess.run(
                [
                    str(bench_exe),
                    "--hce",
                    "--hash=24",
                    "--depth=1",
                    f"--fen-file={fen_file}",
                    f"--profile-json={profile_eq_json}",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(bench_eq.returncode, 0, bench_eq.stderr)
            self.assertEqual(bench_eq.stderr, "")
            profile_eq = json.loads(profile_eq_json.read_text(encoding="utf-8"))
            self.assertEqual(profile_eq["hash_mb"], 24)
            self.assertEqual(profile_eq["positions"][0]["hash_mb"], 24)

        for bad_limit_args in (
            ["--hce", "--limit", "0"],
            ["--hce", "--limit=abc"],
            ["--hce", "--limit="],
        ):
            bad_limit = subprocess.run(
                [str(bench_exe), *bad_limit_args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(bad_limit.returncode, 2, bad_limit.stdout)

        bad_bench_hash = subprocess.run(
            [str(bench_exe), "--hce", "--hash", "0"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(bad_bench_hash.returncode, 2, bad_bench_hash.stdout)

        empty_bench_hash = subprocess.run(
            [str(bench_exe), "--hce", "--hash="],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(empty_bench_hash.returncode, 2, empty_bench_hash.stdout)

    def test_koi_bench_epd_parsing_and_error_handling(self) -> None:
        bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)
        with tempfile.TemporaryDirectory() as bench_tmp:
            bench_dir = pathlib.Path(bench_tmp)
            epd_file = bench_dir / "suite.epd"
            epd_file.write_text(
                '6k1/5ppp/8/8/8/8/8/3R2K1 w - - bm Rd8#; id "BackRankMate";\n'
                '6k1/5ppp/8/8/8/8/8/3R2K1 w - - am Re1; id "AvoidRe1";\n'
                '6k1/5ppp/8/8/8/8/8/3R2K1 w - - c0 "note; with | pipe"; bm Ra1 Rb1 Rc1 Rd8#; id "Quoted;Pipe|4bm";\n'
                "Opening | e4 e5 Nf3\n",
                encoding="utf-8",
            )
            epd_profile_json = bench_dir / "suite_epd.json"
            bench_epd = subprocess.run(
                [
                    str(bench_exe),
                    "--hce",
                    "--epd",
                    str(epd_file),
                    "--depth",
                    "2",
                    "--profile-json",
                    str(epd_profile_json),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(bench_epd.returncode, 0, bench_epd.stderr)
            self.assertIn("position BackRankMate ", bench_epd.stdout)
            self.assertIn("expected d1d8 move d1d8 match 1", bench_epd.stdout)
            self.assertIn("position AvoidRe1 ", bench_epd.stdout)
            self.assertIn("avoid d1e1 move d1d8 match 1", bench_epd.stdout)
            self.assertIn("position Quoted;Pipe|4bm ", bench_epd.stdout)
            self.assertIn("expected d1a1 move d1d8 match 1", bench_epd.stdout)
            self.assertIn("position Opening ", bench_epd.stdout)
            epd_profile = json.loads(epd_profile_json.read_text(encoding="utf-8"))
            self.assertEqual(epd_profile["positions"][2]["id"], "Quoted;Pipe|4bm")
            self.assertEqual(
                epd_profile["positions"][2]["accepted_moves"],
                ["d1a1", "d1b1", "d1c1", "d1d8"],
            )

            for filename, content, expected_err in (
                ("bad.epd", '6k1/5ppp/8/8/8/8/8/3R2K1 w - - bm Qh9#; id "Bad";\n', "illegal EPD bm move"),
                ("bad_am.epd", '6k1/5ppp/8/8/8/8/8/3R2K1 w - - am Qh9#; id "BadAm";\n', "illegal EPD am move"),
                ("bad_hmvc.epd", '6k1/5ppp/8/8/8/8/8/3R2K1 w - - hmvc abc; id "BadHmvc";\n', "invalid EPD hmvc value"),
            ):
                bad_file = bench_dir / filename
                bad_file.write_text(content, encoding="utf-8")
                bad_proc = subprocess.run(
                    [str(bench_exe), "--hce", "--epd", str(bad_file), "--depth", "1"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                    check=False,
                )
                self.assertNotEqual(bad_proc.returncode, 0)
                self.assertIn(expected_err, bad_proc.stderr)

    def test_koi_bench_epd_clocks_and_limit_cli(self) -> None:
        bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)
        with tempfile.TemporaryDirectory() as bench_tmp:
            bench_dir = pathlib.Path(bench_tmp)
            epd_file = bench_dir / "suite.epd"
            epd_file.write_text(
                '6k1/5ppp/8/8/8/8/8/3R2K1 w - - bm Rd8#; id "BackRankMate";\n'
                '6k1/5ppp/8/8/8/8/8/3R2K1 w - - am Re1; id "AvoidRe1";\n'
                "Opening | e4 e5 Nf3\n",
                encoding="utf-8",
            )
            clocked_epd = bench_dir / "clocked.epd"
            clocked_epd.write_text(
                '6k1/5ppp/8/8/8/8/8/3R2K1 w - - bm Rd8#; hmvc 12; fmvn 34; id "ClockedEpd";\n',
                encoding="utf-8",
            )
            clocked_json = bench_dir / "clocked.json"
            clocked_bench = subprocess.run(
                [
                    str(bench_exe),
                    "--hce",
                    "--epd",
                    str(clocked_epd),
                    "--depth",
                    "1",
                    "--profile-json",
                    str(clocked_json),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(clocked_bench.returncode, 0, clocked_bench.stderr)
            clocked_profile = json.loads(clocked_json.read_text(encoding="utf-8"))
            self.assertEqual(
                clocked_profile["positions"][0]["fen"],
                "6k1/5ppp/8/8/8/8/8/3R2K1 w - - 12 34",
            )

            limit1_json = bench_dir / "limit1.json"
            bench_limit1 = subprocess.run(
                [
                    str(bench_exe),
                    "--hce",
                    "--epd",
                    str(epd_file),
                    "--depth",
                    "1",
                    "--limit",
                    "1",
                    "--profile-json",
                    str(limit1_json),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(bench_limit1.returncode, 0, bench_limit1.stderr)
            self.assertEqual(bench_limit1.stderr, "")
            self.assertIn(" limit 1", bench_limit1.stdout)
            limit1_rows = [line for line in bench_limit1.stdout.splitlines() if line.startswith("position ")]
            self.assertEqual(len(limit1_rows), 1, bench_limit1.stdout)
            limit1_profile = json.loads(limit1_json.read_text(encoding="utf-8"))
            self.assertEqual(len(limit1_profile["positions"]), 1)

            bench_limit2 = subprocess.run(
                [str(bench_exe), "--hce", "--epd", str(epd_file), "--depth", "1", "--limit=2"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(bench_limit2.returncode, 0, bench_limit2.stderr)
            self.assertEqual(bench_limit2.stderr, "")
            self.assertIn(" limit 2", bench_limit2.stdout)
            limit2_rows = [line for line in bench_limit2.stdout.splitlines() if line.startswith("position ")]
            self.assertEqual(len(limit2_rows), 2, bench_limit2.stdout)

    def test_developer_tool_help_and_version_flags(self) -> None:
        perft_exe = _resolve_tool("KOI_PERFT_EXE", "koi-perft", self.engine)
        replay_exe = _resolve_tool("KOI_REPLAY_EXE", "koi-replay", self.engine)
        bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)
        eval_features_exe = _resolve_tool("KOI_EVAL_FEATURES_EXE", "koi-eval-features", self.engine)
        nnue_fixture_exe = _resolve_tool("KOI_NNUE_FIXTURE_EXE", "koi-nnue-fixture", self.engine)
        for tool_exe, expected_prefix in (
            (eval_features_exe, "usage: koi-eval-features"),
            (nnue_fixture_exe, "usage: koi-nnue-fixture"),
        ):
            for flag in ("-h", "--help"):
                proc = subprocess.run([str(tool_exe), flag], capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
                self.assertEqual(proc.returncode, 0, f"{tool_exe} {flag}: {proc.stderr}")
                self.assertIn(expected_prefix, proc.stdout)

        for tool_exe, stem in (
            (perft_exe, "koi-perft"),
            (replay_exe, "koi-replay"),
            (bench_exe, "koi-bench"),
            (eval_features_exe, "koi-eval-features"),
            (nnue_fixture_exe, "koi-nnue-fixture"),
        ):
            for flag in ("-v", "--version"):
                proc = subprocess.run([str(tool_exe), flag], capture_output=True, text=True, encoding="utf-8", timeout=15, check=False)
                self.assertEqual(proc.returncode, 0, f"{tool_exe} {flag}: {proc.stderr}")
                self.assertEqual(proc.stderr, "")
                line = proc.stdout.strip()
                self.assertTrue(line.startswith(f"{stem} "), f"{stem} {flag}: {line!r}")
                self.assertIn("(", line)
                self.assertIn(")", line)

    def test_nnue_fixture_generation_and_inspection_cli(self) -> None:
        nnue_fixture_exe = _resolve_tool("KOI_NNUE_FIXTURE_EXE", "koi-nnue-fixture", self.engine)
        with tempfile.TemporaryDirectory() as tmpdir:
            v9_path = pathlib.Path(tmpdir) / "fixture-v9.nnue"
            gen = subprocess.run(
                [str(nnue_fixture_exe), "--arch", "v9", "--output", str(v9_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            inspected = self._run(["nnue", str(v9_path)], disable_nnue=True)
            self.assertEqual(inspected.returncode, 0, inspected.stderr)
            self.assertIn("Format version : v9", inspected.stdout)
            self.assertIn("Feature set    : halfka-hm-v2", inspected.stdout)
            self.assertIn("Status         : valid (checksum verified)", inspected.stdout)

            nnue_opts = self._run(["--nnue", str(v9_path), "options"], disable_nnue=True)
            self.assertEqual(nnue_opts.returncode, 0, nnue_opts.stderr)
            self.assertIn("Evaluator       : NNUE", nnue_opts.stdout)
            self.assertIn("fixture-v9.nnue (boot)", nnue_opts.stdout)

            v9_eq_path = pathlib.Path(tmpdir) / "fixture-v9-eq.nnue"
            gen_eq = subprocess.run(
                [str(nnue_fixture_exe), "--arch=v9", f"--output={v9_eq_path}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(gen_eq.returncode, 0, gen_eq.stderr)
            inspected_eq = self._run(["nnue", str(v9_eq_path)], disable_nnue=True)
            self.assertEqual(inspected_eq.returncode, 0, inspected_eq.stderr)
            self.assertIn("Format version : v9", inspected_eq.stdout)
            self.assertIn("Status         : valid (checksum verified)", inspected_eq.stdout)

            for arch, expected_feature_set in (
                ("v13", "halfka-hm-v2"),
                ("v14", "halfka-hm32-v1"),
            ):
                arch_path = pathlib.Path(tmpdir) / f"fixture-{arch}.nnue"
                gen_arch = subprocess.run(
                    [str(nnue_fixture_exe), "--arch", arch, "--output", str(arch_path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                    check=False,
                )
                self.assertEqual(gen_arch.returncode, 0, gen_arch.stderr)
                inspected_arch = self._run(["nnue", str(arch_path)], disable_nnue=True)
                self.assertEqual(inspected_arch.returncode, 0, inspected_arch.stderr)
                self.assertIn(f"Format version : {arch}", inspected_arch.stdout)
                self.assertIn(f"Feature set    : {expected_feature_set}", inspected_arch.stdout)
                self.assertIn("Status         : valid (checksum verified)", inspected_arch.stdout)

    def test_eval_features_nnue_hce_epd_and_limit_cli(self) -> None:
        bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)
        eval_features_exe = _resolve_tool("KOI_EVAL_FEATURES_EXE", "koi-eval-features", self.engine)
        nnue_fixture_exe = _resolve_tool("KOI_NNUE_FIXTURE_EXE", "koi-nnue-fixture", self.engine)
        with tempfile.TemporaryDirectory() as tmpdir:
            v9_path = pathlib.Path(tmpdir) / "fixture-v9.nnue"
            gen = subprocess.run(
                [str(nnue_fixture_exe), "--arch", "v9", "--output", str(v9_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)

            fen_txt = pathlib.Path(tmpdir) / "positions.fen"
            fen_txt.write_text(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1;0;e2e4\n",
                encoding="utf-8",
            )
            csv_path = pathlib.Path(tmpdir) / "nnue_evals.csv"
            eval_nnue = subprocess.run(
                [str(eval_features_exe), f"--nnue={v9_path}", f"--input={fen_txt}", f"--output={csv_path}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(eval_nnue.returncode, 0, eval_nnue.stderr)
            self.assertEqual(eval_nnue.stderr, "")
            csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(csv_lines), 2, csv_lines)
            self.assertEqual(csv_lines[0], "fen,label_cp,nnue_cp")
            self.assertIsInstance(int(csv_lines[1].split(",")[2]), int)

            eval_hce = subprocess.run(
                [str(eval_features_exe), "--hce", f"--input={fen_txt}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(eval_hce.returncode, 0, eval_hce.stderr)
            self.assertEqual(eval_hce.stderr, "")
            self.assertTrue(eval_hce.stdout.startswith("fen,label_cp,hce_cp\n"), eval_hce.stdout)

            epd_txt = pathlib.Path(tmpdir) / "positions.epd"
            epd_txt.write_text(
                '6k1/5ppp/8/8/8/8/8/3R2K1 w - - bm Rd8#; id "BackRank";\n'
                "4k3/8/8/8/8/8/4P3/4K3 w - -\n",
                encoding="utf-8",
            )
            eval_epd = subprocess.run(
                [str(eval_features_exe), "--hce", f"--input={epd_txt}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(eval_epd.returncode, 0, eval_epd.stderr)
            self.assertEqual(eval_epd.stderr, "")
            epd_lines = eval_epd.stdout.splitlines()
            self.assertEqual(len(epd_lines), 3, epd_lines)
            self.assertEqual(epd_lines[0], "fen,label_cp,hce_cp")
            for row in epd_lines[1:]:
                self.assertEqual(row.split(",")[1], "")
                self.assertIsInstance(int(row.split(",")[2]), int)

            bom_epd_txt = pathlib.Path(tmpdir) / "bom_positions.epd"
            bom_epd_txt.write_text(
                "\ufeff" + '6k1/5ppp/8/8/8/8/8/3R2K1 w - - bm Rd8#; id "BomMate";\n',
                encoding="utf-8",
            )
            eval_bom = subprocess.run(
                [str(eval_features_exe), "--hce", f"--input={bom_epd_txt}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(eval_bom.returncode, 0, eval_bom.stderr)
            self.assertEqual(eval_bom.stderr, "")
            self.assertEqual(len(eval_bom.stdout.splitlines()), 2, eval_bom.stdout)

            bench_bom = subprocess.run(
                [str(bench_exe), "--hce", f"--epd={bom_epd_txt}", "--depth", "2"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=20,
                check=False,
            )
            self.assertEqual(bench_bom.returncode, 0, bench_bom.stderr)
            self.assertIn("BomMate", bench_bom.stdout)
            self.assertIn("expected d1d8 move d1d8 match 1", bench_bom.stdout)

            limit_corpus = (
                "# comment\n"
                "   \n"
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n"
                "6k1/5ppp/8/8/8/8/8/3R2K1 w - -\n"
                "4k3/8/8/8/8/8/4P3/4K3 w - -\n"
            )
            for args_extra, expected_rows in ((["--limit", "1"], 2), (["--limit=2"], 3)):
                limited = subprocess.run(
                    [str(eval_features_exe), "--hce", *args_extra],
                    input=limit_corpus,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                    check=False,
                )
                self.assertEqual(limited.returncode, 0, limited.stderr)
                self.assertEqual(limited.stderr, "")
                self.assertEqual(len(limited.stdout.splitlines()), expected_rows, limited.stdout)

    def test_eval_features_and_nnue_fixture_argument_validation(self) -> None:
        eval_features_exe = _resolve_tool("KOI_EVAL_FEATURES_EXE", "koi-eval-features", self.engine)
        nnue_fixture_exe = _resolve_tool("KOI_NNUE_FIXTURE_EXE", "koi-nnue-fixture", self.engine)
        for bad_eval_args in (["--nnue"], ["--input="], ["--output"], ["--limit"], ["--limit", "0"], ["--limit=abc"]):
            bad_eval = subprocess.run(
                [str(eval_features_exe), *bad_eval_args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(bad_eval.returncode, 2, bad_eval.stdout)
            self.assertTrue("missing value for" in bad_eval.stderr or "invalid --limit" in bad_eval.stderr, bad_eval.stderr)

        for bad_fixture_args, expected_err in (
            (["--arch"], "missing value for --arch"),
            (["--output="], "missing value for --output"),
            (["--arch=v7", "--output=out.nnue"], "unsupported architecture"),
            (["--arch", "--help", "--output", "out.nnue"], "unsupported architecture"),
            (["--bogus", "--help"], "unknown argument"),
            (["--bogus"], "unknown argument"),
        ):
            bad_fixture = subprocess.run(
                [str(nnue_fixture_exe), *bad_fixture_args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(bad_fixture.returncode, 2, bad_fixture.stdout)
            self.assertIn(expected_err, bad_fixture.stderr)

        with tempfile.TemporaryDirectory() as tmpdir:
            dir_out = subprocess.run(
                [str(nnue_fixture_exe), "--arch", "v4", "--output", tmpdir],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(dir_out.returncode, 2, dir_out.stdout)
            self.assertIn("is a directory", dir_out.stderr)

            net_path = pathlib.Path(tmpdir) / "protect.nnue"
            gen = subprocess.run(
                [str(nnue_fixture_exe), "--arch", "v4", "--output", str(net_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            before_bytes = net_path.read_bytes()
            in_place = subprocess.run(
                [str(eval_features_exe), "--nnue", str(net_path), "--output", str(net_path)],
                input="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(in_place.returncode, 2, in_place.stdout)
            self.assertIn("must not overwrite --nnue in place", in_place.stderr)
            self.assertEqual(net_path.read_bytes(), before_bytes)

    def test_cli_subcommand_conflict_and_tool_help_ordering(self) -> None:
        bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)
        replay_exe = _resolve_tool("KOI_REPLAY_EXE", "koi-replay", self.engine)

        for conflicting_args, expected_err in (
            (["bench", "4", "16", "1", "perft", "1"], "multiple one-shot subcommands cannot be combined"),
            (["options", "bench", "4"], "multiple one-shot subcommands cannot be combined"),
            (["compiler", "options"], "multiple one-shot subcommands cannot be combined"),
            (["--engine-json", "bench", "4"], "--engine-json cannot be combined"),
            (["--engine-json", "-c", "uci"], "--engine-json cannot be combined"),
        ):
            with self.subTest(conflicting_args=conflicting_args):
                proc = self._run(conflicting_args, disable_nnue=True)
                self.assertEqual(proc.returncode, 2, proc.stdout)
                self.assertIn(expected_err, proc.stderr)

        for bad_bench_args in (["--bogus", "--help"], ["--nnue", "--help"]):
            with self.subTest(bad_bench_args=bad_bench_args):
                proc = subprocess.run(
                    [str(bench_exe), *bad_bench_args],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, proc.stdout)

        replay_help = subprocess.run(
            [str(replay_exe), "--pgn", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(replay_help.returncode, 0, replay_help.stderr)
        self.assertIn("usage: koi-replay", replay_help.stdout)

        replay_bad = subprocess.run(
            [str(replay_exe), "--bogus", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(replay_bad.returncode, 2, replay_bad.stdout)
        self.assertIn("unknown option", replay_bad.stderr)

    def test_unicode_paths_across_cli_argv_and_env(self) -> None:
        nnue_fixture_exe = _resolve_tool("KOI_NNUE_FIXTURE_EXE", "koi-nnue-fixture", self.engine)
        eval_features_exe = _resolve_tool("KOI_EVAL_FEATURES_EXE", "koi-eval-features", self.engine)
        bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)

        with tempfile.TemporaryDirectory() as tmpdir:
            unicode_dir = pathlib.Path(tmpdir) / "caf\u00e9-Nguy\u1ec5n-\u2654"
            unicode_dir.mkdir(parents=True, exist_ok=True)
            net_path = unicode_dir / "koi-\u2654.nnue"
            csv_path = unicode_dir / "eval-\u2654.csv"

            gen = subprocess.run(
                [str(nnue_fixture_exe), "--arch", "v4", "--output", str(net_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            self.assertTrue(net_path.is_file(), f"expected generated fixture at {net_path}")

            # Direct CLI argv Unicode path (verifies UTF-8 activeCodePage on Windows).
            inspect_argv = self._run(["nnue", str(net_path)], disable_nnue=True)
            self.assertEqual(inspect_argv.returncode, 0, inspect_argv.stderr)
            self.assertIn("Status         : valid (checksum verified)", inspect_argv.stdout)

            # Environment variable Unicode path across CPU-selector re-exec.
            inspect_env = self._run(["nnue"], extra_env={"KOI_NNUE_PATH": str(net_path)})
            self.assertEqual(inspect_env.returncode, 0, inspect_env.stderr)
            self.assertIn("Status         : valid (checksum verified)", inspect_env.stdout)

            # --nnue flag forwarded through CPU selector into eval.
            eval_argv = self._run(["--nnue", str(net_path), "eval"], disable_nnue=True)
            self.assertEqual(eval_argv.returncode, 0, eval_argv.stderr)
            self.assertIn("Evaluator      : NNUE", eval_argv.stdout)

            # Companion tool reading and writing Unicode paths via argv.
            features_proc = subprocess.run(
                [str(eval_features_exe), "--nnue", str(net_path), "--output", str(csv_path)],
                input="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(features_proc.returncode, 0, features_proc.stderr)
            self.assertTrue(csv_path.is_file(), f"expected CSV output at {csv_path}")
            self.assertIn("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", csv_path.read_text(encoding="utf-8"))

            # Polyglot opening book and Syzygy path handling under Unicode directories.
            book_path = unicode_dir / "book-\u2654.bin"
            key_proc = self._run(["key"], disable_nnue=True)
            self.assertEqual(key_proc.returncode, 0, key_proc.stderr)
            polyglot_key = None
            for line in key_proc.stdout.splitlines():
                if line.startswith("Polyglot key : "):
                    polyglot_key = int(line.split(":", 1)[1].strip(), 16)
                    break
            self.assertIsNotNone(polyglot_key, key_proc.stdout)
            book_path.write_bytes(struct.pack(">QHHI", polyglot_key, (12 << 6) | 28, 100, 0))
            book_proc = self._run(["--book", str(book_path), "book"], disable_nnue=True)
            self.assertEqual(book_proc.returncode, 0, book_proc.stderr)
            self.assertIn("e2e4  weight=100 (100.0%)", book_proc.stdout)

            tb_dir = unicode_dir / "syzygy-\u2654"
            tb_dir.mkdir(parents=True, exist_ok=True)
            (tb_dir / "KQvK.rtbw").write_bytes(b"\x71\xe8\x23\x5d\x01" + b"\x00" * 267)
            tb_proc = self._run(["--syzygy", str(tb_dir), "tb"], disable_nnue=True)
            self.assertEqual(tb_proc.returncode, 0, tb_proc.stderr)
            self.assertIn("Syzygy : loaded (max 3 pieces", tb_proc.stdout)

            # koi-bench reading a UTF-8 BOM + CRLF FEN file and writing an atomic JSON report under Unicode paths.
            fen_path = unicode_dir / "positions-\u2654.fen"
            report_path = unicode_dir / "report-\u2654.json"
            fen_path.write_bytes(
                b"\xef\xbb\xbf# BOM comment\r\n"
                b"start | rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\r\n"
            )
            bench_proc = subprocess.run(
                [
                    str(bench_exe),
                    "--hce",
                    "--depth",
                    "1",
                    "--fen-file",
                    str(fen_path),
                    "--report",
                    str(report_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
            self.assertEqual(bench_proc.returncode, 0, bench_proc.stderr)
            self.assertTrue(report_path.is_file(), f"expected bench report at {report_path}")
            self.assertNotIn(b"\r\n", report_path.read_bytes())
            self.assertEqual([p.name for p in unicode_dir.iterdir() if ".tmp." in p.name], [])
            report_payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report_payload["schema"], "koi-bench-speed-v1")
            self.assertEqual(len(report_payload["positions"]), 1)

    def test_cli_tools_create_nested_output_parents_and_reject_post_depth_help(self) -> None:
        nnue_fixture_exe = _resolve_tool("KOI_NNUE_FIXTURE_EXE", "koi-nnue-fixture", self.engine)
        eval_features_exe = _resolve_tool("KOI_EVAL_FEATURES_EXE", "koi-eval-features", self.engine)
        bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)
        bench_exe = _resolve_tool("KOI_BENCH_EXE", "koi-bench", self.engine)
        perft_exe = _resolve_tool("KOI_PERFT_EXE", "koi-perft", self.engine)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            nested_net = root / "nested" / "nnue" / "fixture.nnue"
            gen = subprocess.run(
                [str(nnue_fixture_exe), "--arch", "v4", "--output", str(nested_net)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            self.assertTrue(nested_net.is_file())
            self.assertEqual(
                [p.name for p in nested_net.parent.iterdir() if ".tmp." in p.name], []
            )

            nested_csv = root / "nested" / "csv" / "out.csv"
            for fen_line in (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n",
                "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1\n",
            ):
                csv_proc = subprocess.run(
                    [str(eval_features_exe), "--hce", "--output", str(nested_csv)],
                    input=fen_line,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=15,
                    check=False,
                )
                self.assertEqual(csv_proc.returncode, 0, csv_proc.stderr)
                self.assertTrue(nested_csv.is_file())
                self.assertNotIn(b"\r\n", nested_csv.read_bytes())
                self.assertEqual(
                    [p.name for p in nested_csv.parent.iterdir() if ".tmp." in p.name], []
                )
            self.assertIn("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1", nested_csv.read_text(encoding="utf-8"))

            nested_profile = root / "nested" / "bench" / "profile.json"
            bench_proc = subprocess.run(
                [str(bench_exe), "--hce", "--depth", "1", "--profile-json", str(nested_profile)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=False,
            )
            self.assertEqual(bench_proc.returncode, 0, bench_proc.stderr)
            self.assertTrue(nested_profile.is_file())
            self.assertEqual(
                [p.name for p in nested_profile.parent.iterdir() if ".tmp." in p.name], []
            )
            parsed = json.loads(nested_profile.read_text(encoding="utf-8"))
            self.assertEqual(parsed["schema"], "koi-bench-profile-v1")

        bad_perft = subprocess.run(
            [str(perft_exe), "2", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        self.assertEqual(bad_perft.returncode, 2, bad_perft.stdout)


if __name__ == "__main__":
    unittest.main()
