#!/usr/bin/env python3
"""Adversarial `setoption` parser fuzz for Koi.

Sends random option commands across the full UCI option catalog (valid names
with hostile values, malformed setoption syntax, control bytes, quotes, long
strings) before a final healthy search.  Hash/Threads are bounded to invalid or
small values to avoid resource bombs, Protocol stays in UCI mode, and every
case runs in an isolated scratch directory so DebugFile never leaves files in
the workspace or build tree.

    python tests/python/reliability/option_fuzz.py \
        --engine build/release/koi.exe --cases 1000 \
        --workers 6 --out build/tmp/option-fuzz.json
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fuzz_common import (  # noqa: E402
    check_bestmoves,
    check_stderr,
    check_uci_stdout,
    run_fuzz_suite,
    windows_creationflags,
)

# Covers every advertised option in src/koi/detail/uci_option_table.hpp plus
# hidden debug options and a deliberately unknown name.
SAFE_NAMES = [
    "RandomSeed",
    "Hash",
    "Threads",
    "UCI_AnalyseMode",
    "MultiPV",
    "Ponder",
    "OwnBook",
    "BookFile",
    "BookDepth",
    "BookRandom",
    "BookSafety",
    "BookSafetyDepth",
    "Clear Hash",
    "UCI_ShowWDL",
    "Move Overhead",
    "Dynamic Overhead",
    "Slow Mover",
    "Contempt",
    "SyzygyPath",
    "SyzygyProbeDepth",
    "SyzygyProbeLimit",
    "SyzygyInteriorDepth",
    "Syzygy50MoveRule",
    "EvalFile",
    "EvalMode",
    "Protocol",
    "Debug",
    "DebugFile",
    "NoSuchOption",
]
SYNTAX = [
    "setoption",
    "setoption name",
    "setoption name BookFile",
    "setoption name BookFile value",
    "setoption value x",
    "setoption name  value x",
    "SetOption Name OwnBook Value true",
    " setoption  name  OwnBook  value  maybe ",
]
SPECIAL_VALUES = [
    "",
    " ",
    '""',
    "C:\\Program Files\\koi book.bin",
    "\\\\server\\share\\book.bin",
    ";;;",
    ":::",
    "e2e4",
    "true",
    "false",
    "maybe",
    "123456789012345678901234567890",
    "-1",
    "0",
    "1",
    "\x00",
    "\x01\x02\x7f",
    "\u00fc\u4e2d\u6587",
    "a" * 4096,
    "a" * 16384,
]


def random_name(rng: random.Random) -> str:
    style = rng.randrange(5)
    if style < 3:
        return rng.choice(SAFE_NAMES)
    if style == 3:
        return "".join(
            rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz0123456789-")
            for _ in range(rng.randint(0, 40))
        )
    return rng.choice(["Hash", "Threads", "Hash ", " Threads"])


def random_value(rng: random.Random) -> str:
    style = rng.randrange(4)
    if style < 2:
        return rng.choice(SPECIAL_VALUES)
    if style == 2:
        return "".join(
            rng.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \\/;:'\"._-")
            for _ in range(rng.randint(0, 60))
        )
    return str(rng.randint(-1000, 100000))


def make_command(rng: random.Random, work_dir: Path) -> str:
    if rng.random() < 0.15:
        return rng.choice(SYNTAX)
    name = random_name(rng)
    value = random_value(rng)
    base = name.strip().lower()
    if base == "hash":
        # Never send a valid multi-hundred-MB Hash request from a fuzzer.
        value = rng.choice(["maybe", "-1", "0", "999999", "abc", ""])
    elif base == "threads":
        value = rng.choice(["1", "2", "maybe", "-1", "99999"])
    elif base == "protocol":
        # Keep the transcript in UCI mode; cross-protocol switching is covered
        # by protocol_mode_fuzz.py.
        value = rng.choice(["uci", "UCI", "invalid", "", "maybe", "xboardx"])
    elif base == "evalmode":
        value = rng.choice(["hce", "nnue", "HCE", "NNUE", "invalid", ""])
    elif base == "debugfile":
        # Keep every openable DebugFile path absolute inside work_dir so
        # DebugLog never writes beside the engine binary or races across workers.
        debug_value = rng.choice([
            str(work_dir / "fuzz-debug.log"),
            str(work_dir / "with spaces.log"),
            str(work_dir / "\u00fc\u4e2d\u6587.log"),
            str(work_dir / "missing_dir" / "log.txt"),
            str(work_dir / ("a" * 4096)),
            f'"{work_dir / "quoted.log"}"',
            str(work_dir / "bad\x00name.log"),
            str(work_dir / "bad\x01\x02\x7f.log"),
        ])
        return f"setoption name {name} value {debug_value}"
    elif base == "clear hash" and rng.random() < 0.7:
        return f"setoption name {name}"
    if rng.random() < 0.1:
        return f"setoption name {name}"
    return f"setoption name {name} value {value}"


def run_case(config: dict) -> dict:
    rng = random.Random(20261101 + config["case"])
    result = {
        "case": config["case"],
        "commands": [],
        "exit": None,
        "timeout": False,
        "bestmoves": [],
        "bad_stderr": [],
        "bad_stdout": [],
    }
    debug_leak_path = Path(config["engine"]).parent / "koi-debug.log"
    before_stat = debug_leak_path.stat() if debug_leak_path.exists() else None
    try:
        with tempfile.TemporaryDirectory(prefix="koi-opt-fuzz-") as tmpdir:
            work_dir = Path(tmpdir) / "run"
            work_dir.mkdir()
            commands = [make_command(rng, work_dir) for _ in range(rng.randint(5, 40))]
            result["commands"] = commands[:12]
            transcript_lines = [
                "uci",
                "isready",
                f"setoption name DebugFile value {work_dir / 'koi-debug.log'}",
                "isready",
            ]
            for command in commands:
                transcript_lines.append(command)
                transcript_lines.append("isready")
            transcript_lines += ["position startpos", "go depth 1", "stop", "quit"]
            transcript = "\n".join(transcript_lines) + "\n"
            proc = subprocess.run(
                [config["engine"]],
                input=transcript,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=os.environ.copy(),
                cwd=str(work_dir),
                timeout=20,
                check=False,
                **windows_creationflags(),
            )
        result["exit"] = proc.returncode
        if proc.returncode != 0:
            result["bad_stderr"].append(f"exit {proc.returncode}")
        bestmoves, move_errors = check_bestmoves(proc.stdout, exact_one=True)
        result["bestmoves"] = bestmoves
        result["bad_stdout"].extend(move_errors)
        result["bad_stdout"].extend(check_uci_stdout(proc.stdout))
        bad_stderr, _ = check_stderr(proc.stderr)
        result["bad_stderr"].extend(bad_stderr)
        after_stat = debug_leak_path.stat() if debug_leak_path.exists() else None
        if after_stat is not None and (
            before_stat is None
            or after_stat.st_mtime_ns != before_stat.st_mtime_ns
            or after_stat.st_size != before_stat.st_size
        ):
            result["bad_stderr"].append("leaked koi-debug.log beside engine binary")
    except subprocess.TimeoutExpired:
        result["timeout"] = True
        result["bad_stderr"].append("timeout")
    return result


def main() -> int:
    return run_fuzz_suite(
        run_case,
        default_cases=1000,
        default_workers=min(6, os.cpu_count() or 2),
        fail_detail_fn=lambda r: f"commands={r['commands']!r}",
    )


if __name__ == "__main__":
    sys.exit(main())
