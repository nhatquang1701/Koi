#!/usr/bin/env python3
"""Adversarial FEN parser fuzz for Koi.

Feeds mutated/random FEN-like lines to a real UCI session after a known-good
position.  Expected outcomes: exit 0, no hang, valid UCI stdout, at most
position-error diagnostics on stderr, and exactly one legal bestmove from the
final healthy startpos search.  Wrongly accepted FENs are fine as long as the
engine stays safe.

    python tests/python/reliability/fen_fuzz.py \
        --engine build/release/koi.exe --cases 2000 \
        --workers 6 --out build/tmp/fen-fuzz.json
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fuzz_common import (  # noqa: E402
    check_bestmoves,
    check_stderr,
    check_uci_stdout,
    load_fixture_lines,
    run_fuzz_suite,
    windows_creationflags,
)

PIECES = "pnbrqkPNBRQK"
BOARD_CHARS = PIECES + "12345678"
SIDE = ["w", "b", "x", "", "white"]
CASTLE = ["KQkq", "K", "k", "-", "KQk", "ABCD", "", "KQkqKQkq"]
EP = ["-", "e3", "e6", "a1", "z9", "", "e9", "a3"]


def random_board(rng: random.Random) -> str:
    style = rng.randrange(6)
    if style == 0:
        # Plausible-looking but random piece placement.
        rows = []
        for _ in range(8):
            row = []
            empty = 8
            while empty > 0:
                if rng.random() < 0.55:
                    row.append(rng.choice(PIECES))
                    empty -= 1
                else:
                    count = rng.randint(1, min(8, empty))
                    row.append(str(count))
                    empty -= count
            rows.append("".join(row))
        return "/".join(rows)
    if style == 1:
        # Valid startpos with random mutations.
        board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
        for _ in range(rng.randint(1, 6)):
            index = rng.randrange(len(board))
            board = board[:index] + rng.choice(BOARD_CHARS + "/") + board[index + 1 :]
        return board
    if style == 2:
        return "/".join(
            "".join(rng.choice(BOARD_CHARS) for _ in range(rng.randint(0, 12)))
            for _ in range(rng.randint(0, 10))
        )
    if style == 3:
        return "".join(rng.choice(string_guard()) for _ in range(rng.randint(0, 80)))
    if style == 4:
        return "/".join(
            rng.choice(["8", "8/8", "k7", "K7", "3k4", "3K4", "4k3", "4K3"])
            for _ in range(rng.randint(1, 8))
        )
    return rng.choice(
        [
            "",
            " ",
            "8/8/8/8/8/8/8/8",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R",
            "\u265a\u265b\u265c\u265d\u265e\u265f",
        ]
    )


def string_guard() -> str:
    return PIECES + "12345678/- wKQkqabcdefgh0"


# Load at import time so spawned multiprocessing workers (Windows/macOS)
# receive the fixture corpus rather than falling back to startpos.
FIXTURE_FENS: list[str] = load_fixture_lines(
    Path(__file__).resolve().parents[3] / "tests/data/reliability/valid-fens.txt"
)


def make_valid_fen(rng: random.Random) -> str:
    if not FIXTURE_FENS:
        return "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    return rng.choice(FIXTURE_FENS)


def make_fen(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return make_valid_fen(rng)
    board = random_board(rng)
    side = rng.choice(SIDE)
    castle = rng.choice(CASTLE)
    ep = rng.choice(EP)
    halfmove = rng.choice(["0", "1", "-1", "999999999", "abc", "", "65536"])
    fullmove = rng.choice(["1", "0", "-4", "999999999", "x", ""])
    separator = rng.choice([" ", "  ", "\t"])
    fields = [board, side, castle, ep, halfmove, fullmove]
    return separator.join(fields)


def run_case(config: dict) -> dict:
    rng = random.Random(20261101 + config["case"])
    fen = make_fen(rng)
    # Newlines/NULs would split the command; keep one line.
    fen = fen.replace("\n", " ").replace("\r", " ").replace("\x00", " ")
    transcript = (
        "uci\nisready\n"
        "position startpos\n"
        f"position fen {fen}\n"
        "go depth 1\nstop\nquit\n"
    )
    result = {
        "case": config["case"],
        "fen": fen,
        "exit": None,
        "timeout": False,
        "bestmoves": [],
        "bad_stderr": [],
        "bad_stdout": [],
        "position_error": False,
    }
    try:
        proc = subprocess.run(
            [config["engine"]],
            input=transcript,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=os.environ.copy(),
            timeout=15,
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
        bad_stderr, saw_pos_err = check_stderr(proc.stderr)
        result["bad_stderr"].extend(bad_stderr)
        result["position_error"] = saw_pos_err
    except subprocess.TimeoutExpired:
        result["timeout"] = True
        result["bad_stderr"].append("timeout")
    return result


def main() -> int:
    return run_fuzz_suite(
        run_case,
        default_cases=2000,
        default_workers=min(6, os.cpu_count() or 2),
        fail_detail_fn=lambda r: f"fen={r['fen']!r}",
        extra_summary_fn=lambda results: {
            "accepted_without_position_error": sum(
                1
                for r in results
                if not r["position_error"] and r["exit"] == 0 and r["bestmoves"]
            ),
            "fixture_fens": len(FIXTURE_FENS),
        },
        progress_step_cap=200,
    )


if __name__ == "__main__":
    sys.exit(main())
