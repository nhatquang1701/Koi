#!/usr/bin/env python3
"""Adversarial UCI move-list fuzz for Koi.

Feeds mutated move sequences to `position startpos moves ...` and verifies the
engine never crashes or hangs: exit 0, valid UCI stdout, stderr only
`UCI position error:` lines, and exactly one legal bestmove from the retained
position.

    python tests/python/reliability/move_fuzz.py \
        --engine build/release/koi.exe --cases 2000 \
        --workers 6 --out build/tmp/move-fuzz.json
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

TOKEN_CHARS = "abcdefgh12345678nbrqk"


def random_token(rng: random.Random) -> str:
    style = rng.randrange(6)
    if style == 0:
        return "".join(rng.choice(TOKEN_CHARS) for _ in range(rng.randint(0, 8)))
    if style == 1:
        return rng.choice(
            ["e2e4", "e7e5", "g1f3", "b8c6", "e1g1", "e1h1", "e7e8q", "e7e8", "0000", "--", "null"]
        )
    if style == 2:
        return "e2e4\x01"
    if style == 3:
        return rng.choice(["E2E4", "e2E4", "e2e9", "i2i4", "e2e4q", "e2e4k"])
    if style == 4:
        return " ".join(rng.choice(TOKEN_CHARS) for _ in range(rng.randint(1, 4)))
    return rng.choice(["", " ", "\t"])


# Load at import time so spawned multiprocessing workers (Windows/macOS)
# receive the real game move-list corpus instead of random fallback tokens.
FIXTURE_MOVE_LISTS: list[list[str]] = [
    line.split()
    for line in load_fixture_lines(
        Path(__file__).resolve().parents[3]
        / "tests/data/reliability/valid-move-lists.txt"
    )
]


def random_game_moves(rng: random.Random) -> list[str]:
    if not FIXTURE_MOVE_LISTS:
        return [random_token(rng) for _ in range(rng.randint(1, 20))]
    return list(rng.choice(FIXTURE_MOVE_LISTS))


def make_moves(rng: random.Random) -> list[str]:
    style = rng.randrange(6)
    if style == 0:
        return random_game_moves(rng)
    if style == 1:
        moves = random_game_moves(rng)
        if moves:
            index = rng.randrange(len(moves))
            moves[index] = random_token(rng)
        return moves
    if style == 2:
        return [random_token(rng) for _ in range(rng.randint(0, 40))]
    if style == 3:
        return random_game_moves(rng)[: rng.randint(0, 30)] + [
            random_token(rng) for _ in range(rng.randint(0, 10))
        ]
    if style == 4:
        # Chess960-style castling tokens and odd promotions.
        return ["e1h1", "e1a1", "e8h8", "e8a8", "e7e8q", "e7e8n", "e2e4"]
    return [random_token(rng) for _ in range(rng.randint(200, 1500))]


def run_case(config: dict) -> dict:
    rng = random.Random(20261101 + config["case"])
    moves = make_moves(rng)
    move_text = " ".join(moves).strip()
    transcript = (
        "uci\nisready\n"
        f"position startpos moves {move_text}\n"
        "go depth 1\nstop\nquit\n"
    )
    result = {
        "case": config["case"],
        "moves": move_text[:400],
        "token_count": len(moves),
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
        fail_detail_fn=lambda r: f"moves={r['moves']!r}",
        extra_summary_fn=lambda results: {
            "accepted_without_position_error": sum(
                1
                for r in results
                if not r["position_error"] and r["exit"] == 0 and r["bestmoves"]
            ),
            "fixture_move_lists": len(FIXTURE_MOVE_LISTS),
            "max_tokens": max((r["token_count"] for r in results), default=0),
        },
    )


if __name__ == "__main__":
    sys.exit(main())
