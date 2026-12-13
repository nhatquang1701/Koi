#!/usr/bin/env python3
"""Randomized raw UCI-command-line fuzz for Koi.

Sends arbitrary command lines (unknown commands, interactive commands, control
characters, random tokens and fragments) followed by a deterministic healthy
search.  Unknown commands must be inert; stdout must stay valid for the
commands sent; stderr may only contain documented position errors; at least one
legal bestmove must complete.

    python tests/python/reliability/command_fuzz.py \
        --engine build/release/koi.exe --cases 500 \
        --workers 4 --out build/tmp/command-fuzz.json
"""

from __future__ import annotations

import os
import random
import re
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

FRAGMENTS = [
    "uci", "isready", "ucinewgame", "stop", "ponderhit", "go", "position",
    "setoption", "debug", "register", "d", "fen", "epd", "key", "moves", "book", "tb", "eval", "nnue",
    "flip", "makemove", "undo", "history", "pgn", "see", "options", "compiler", "wait", "board",
    "help", "quitx", "setoption name", "position startpos", "go depth",
    "setoption name Hash value",
]
CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PUNCT = " \t/\\;:'\"{}[]()<>|&*#@!$%^~`+-=_,.?"


def _is_valid_display_line(line: str) -> bool:
    return (
        line == " +---+---+---+---+---+---+---+---+"
        or (line.startswith(" | ") and line.endswith((" 1", " 2", " 3", " 4", " 5", " 6", " 7", " 8")))
        or line == "   a   b   c   d   e   f   g   h"
        or line.startswith(("Fen   : ", "Key   : ", "Side  : ", "Check : ", "Moves : ", "State : "))
    )


def _is_valid_eval_line(line: str) -> bool:
    return line.startswith((
        "Evaluator      : ",
        "Side to move   : ",
        "White relative : ",
        "WDL (stm)      : ",
        "Game phase     : ",
        "Network SHA256 : ",
        "Output bucket  : ",
        "Quantization   : ",
        "Term           |",
        "---------------+",
        "Material       |",
        "PST            |",
        "Mobility       |",
        "Pawns          |",
        "King safety    |",
        "Threats        |",
        "Pieces         |",
        "Space & dev    |",
        "Tempo          |",
        "Total (White)  |",
        "Note           : ",
    ))


def _is_valid_compiler_line(line: str) -> bool:
    return line.startswith((
        "Koi ",
        "Compiled by    : ",
        "C++ standard   : ",
        "Architecture   : ",
        "SIMD / ISA     : ",
    ))


def _is_valid_see_line(line: str) -> bool:
    return re.fullmatch(r"SEE [a-h][1-8][a-h][1-8][nbrq]? : [+-]\d+ cp", line) is not None


def _is_valid_help_line(line: str) -> bool:
    return line == "Koi interactive commands:" or line.startswith("  ")


def _is_valid_fen_line(line: str) -> bool:
    fields = line.split()
    return len(fields) == 6 and fields[1] in ("w", "b") and fields[0].count("/") == 7


def _is_valid_epd_line(line: str) -> bool:
    return (
        re.fullmatch(
            r"\S+/\S+/\S+/\S+/\S+/\S+/\S+/\S+ [wb] (?:-|[KQkq]{1,4}) (?:-|[a-h][36]) hmvc \d+; fmvn \d+;",
            line,
        )
        is not None
    )


def _is_valid_key_line(line: str) -> bool:
    return line.startswith(("Position key : ", "Pawn key     : ", "Polyglot key : "))


def _is_valid_moves_line(line: str) -> bool:
    return re.match(r"Legal moves \(\d+\):", line) is not None


def _is_valid_book_line(line: str) -> bool:
    return line.startswith("Opening book : ") or (
        re.fullmatch(r"  [a-h][1-8][a-h][1-8][nbrq]?  weight=\d+ \(\d+\.\d%\)", line) is not None
    )


def _is_valid_tb_line(line: str) -> bool:
    return line.startswith("Syzygy : ")


def _is_valid_nnue_line(line: str) -> bool:
    return line.startswith((
        "NNUE : ",
        "NNUE file      : ",
        "Format version : ",
        "Feature set    : ",
        "Architecture   : ",
        "Quantization   : ",
        "Payload bytes  : ",
        "Payload SHA256 : ",
        "Status         : ",
    ))


def _is_valid_options_line(line: str) -> bool:
    return line.startswith((
        "Protocol        : ",
        "Evaluator       : ",
        "EvalFile        : ",
        "Hash            : ",
        "Threads         : ",
        "MultiPV         : ",
        "Ponder          : ",
        "UCI_AnalyseMode : ",
        "UCI_ShowWDL     : ",
        "Contempt        : ",
        "Move Overhead   : ",
        "Slow Mover      : ",
        "RandomSeed      : ",
        "OwnBook         : ",
        "SyzygyPath      : ",
    ))


def _is_valid_history_line(line: str) -> bool:
    return line.startswith(("Origin  : ", "Plies   : ", "Moves   : ", "SAN     : ", "Command : "))


def _is_valid_pgn_line(line: str) -> bool:
    return (
        line in (
            '[Event "Koi Session"]',
            '[Site "?"]',
            '[Date "????.??.??"]',
            '[Round "?"]',
            '[White "?"]',
            '[Black "?"]',
            '[SetUp "1"]',
        )
        or (line.startswith(('[Result "', '[FEN "')) and line.endswith('"]'))
        or re.fullmatch(r"(?:\d+\.(?:\.\.)?\s+\S+(?:\s+\S+)*\s+)?(?:\*|1-0|0-1|1/2-1/2)", line) is not None
    )


def random_command(rng: random.Random) -> str:
    style = rng.randrange(6)
    if style == 0:
        return rng.choice(FRAGMENTS)
    if style == 1:
        return "".join(rng.choice(CHARS + PUNCT) for _ in range(rng.randint(0, 120)))
    if style == 2:
        return rng.choice(FRAGMENTS) + " " + "".join(
            rng.choice(CHARS + PUNCT) for _ in range(rng.randint(0, 40))
        )
    if style == 3:
        return "".join(
            rng.choice(CHARS + PUNCT + "\x01\x02\x7f")
            for _ in range(rng.randint(1, 60))
        )
    if style == 4:
        return rng.choice(["0", "-1", "999999999999999999999", "nan", "true", "false"])
    return ""


def run_case(config: dict) -> dict:
    rng = random.Random(20261101 + config["case"])
    random_lines: list[str] = []
    for _ in range(rng.randint(4, 24)):
        command = random_command(rng)
        # Never let random input close the session before the healthy tail.
        if command.strip().lower() == "quit":
            command = "stop"
        random_lines.append(command)
    result = {
        "case": config["case"],
        "lines": (["uci", "isready"] + random_lines)[:12],
        "exit": None,
        "timeout": False,
        "bestmoves": [],
        "bad_stderr": [],
        "bad_stdout": [],
    }
    try:
        with tempfile.TemporaryDirectory(prefix="koi-cmd-fuzz-") as tmpdir:
            work_dir = Path(tmpdir) / "run"
            work_dir.mkdir()
            lines = [
                "uci",
                "isready",
                f"setoption name DebugFile value {work_dir / 'koi-debug.log'}",
                "isready",
                *random_lines,
                "position startpos",
                "go depth 1",
                "stop",
                "quit",
            ]
            transcript = "\n".join(lines) + "\n"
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
        bestmoves, move_errors = check_bestmoves(proc.stdout, exact_one=False)
        result["bestmoves"] = bestmoves
        result["bad_stdout"].extend(move_errors)

        sent_tokens = {
            parts[0] for raw_line in lines if (parts := raw_line.split())
        }
        interactive_validators = [
            validator
            for token, validator in (
                ("d", _is_valid_display_line),
                ("fen", _is_valid_fen_line),
                ("epd", _is_valid_epd_line),
                ("key", _is_valid_key_line),
                ("moves", _is_valid_moves_line),
                ("book", _is_valid_book_line),
                ("tb", _is_valid_tb_line),
                ("eval", _is_valid_eval_line),
                ("nnue", _is_valid_nnue_line),
                ("options", _is_valid_options_line),
                ("history", _is_valid_history_line),
                ("pgn", _is_valid_pgn_line),
                ("see", _is_valid_see_line),
                ("compiler", _is_valid_compiler_line),
                ("help", _is_valid_help_line),
            )
            if token in sent_tokens
        ]
        result["bad_stdout"].extend(
            check_uci_stdout(
                proc.stdout,
                extra_validator=(
                    (lambda line: any(v(line) for v in interactive_validators))
                    if interactive_validators
                    else None
                ),
            )
        )
        bad_stderr, _ = check_stderr(proc.stderr)
        result["bad_stderr"].extend(bad_stderr)
    except subprocess.TimeoutExpired:
        result["timeout"] = True
        result["bad_stderr"].append("timeout")
    return result


def main() -> int:
    return run_fuzz_suite(
        run_case,
        default_cases=500,
        default_workers=min(6, os.cpu_count() or 2),
        fail_detail_fn=lambda r: f"lines={r['lines']!r}",
    )


if __name__ == "__main__":
    sys.exit(main())
