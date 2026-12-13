#!/usr/bin/env python3
"""Adversarial `go`/state-machine fuzz for Koi.

Feeds random search-limit combinations and interleaved lifecycle commands, then
a deterministic healthy search and checks crash/hang/protocol invariants.

    python tests/python/reliability/go_fuzz.py \
        --engine build/release/koi.exe --cases 1000 \
        --workers 6 --out build/tmp/go-fuzz.json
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

GO_TOKENS = [
    "depth", "nodes", "mate", "movetime", "wtime", "btime", "winc", "binc",
    "movestogo", "infinite", "ponder", "searchmoves",
]
VALUES = ["0", "1", "-1", "5", "10", "200", "1000", "30000", "999999999999999999999", "abc", "", "2147483647"]
LIFECYCLE = [
    "isready", "ucinewgame", "stop", "ponderhit", "setoption name MultiPV value 2",
    "setoption name MultiPV value 1", "setoption name Ponder value true",
    "setoption name UCI_AnalyseMode value true", "setoption name UCI_AnalyseMode value false",
    "setoption name EvalMode value hce", "setoption name EvalMode value nnue",
    "setoption name Dynamic Overhead value true", "setoption name Dynamic Overhead value false",
    "setoption name Contempt value 25", "setoption name Contempt value 0",
    "setoption name UCI_ShowWDL value true", "setoption name UCI_ShowWDL value false",
    "setoption name Syzygy50MoveRule value false", "setoption name Syzygy50MoveRule value true",
]
MOVES = ["e2e4", "e7e5", "g1f3", "b8c6", "a2a3", "h7h6"]


def random_go(rng: random.Random) -> str:
    style = rng.randrange(5)
    if style == 0:
        return "go"
    if style == 1:
        return rng.choice(["go infinite", "go ponder", "go depth 1", "go movetime 5"])
    tokens: list[str] = []
    for _ in range(rng.randint(1, 5)):
        token = rng.choice(GO_TOKENS)
        if token == "infinite":
            tokens.append("infinite")
        elif token == "ponder":
            tokens.append("ponder")
        elif token == "searchmoves":
            tokens.append("searchmoves")
            tokens.extend(rng.sample(MOVES, rng.randint(0, 3)))
        else:
            tokens.append(f"{token} {rng.choice(VALUES)}")
    return "go " + " ".join(tokens)


# Load at import time so spawned multiprocessing workers (Windows/macOS)
# exercise non-startpos fixture FENs rather than always using startpos.
FIXTURE_FENS: list[str] = load_fixture_lines(
    Path(__file__).resolve().parents[3] / "tests/data/reliability/valid-fens.txt"
)


def random_position(rng: random.Random) -> str:
    if rng.random() < 0.5 or not FIXTURE_FENS:
        return "position startpos"
    return f"position fen {rng.choice(FIXTURE_FENS)}"


def run_case(config: dict) -> dict:
    rng = random.Random(20261101 + config["case"])
    lines = ["uci", "isready"]
    for _ in range(rng.randint(3, 15)):
        kind = rng.randrange(10)
        if kind < 6:
            lines.append(random_go(rng))
        elif kind < 8:
            lines.append(random_position(rng))
        else:
            lines.append(rng.choice(LIFECYCLE))
    # Deterministic healthy search for the completion invariant.
    lines += ["position startpos", "go depth 1", "stop", "quit"]
    transcript = "\n".join(lines) + "\n"
    result = {
        "case": config["case"],
        "lines": lines[:14],
        "exit": None,
        "timeout": False,
        "bestmoves": [],
        "bad_stderr": [],
        "bad_stdout": [],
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
            timeout=25,
            check=False,
            **windows_creationflags(),
        )
        result["exit"] = proc.returncode
        if proc.returncode != 0:
            result["bad_stderr"].append(f"exit {proc.returncode}")
        bestmoves, move_errors = check_bestmoves(proc.stdout, exact_one=False)
        result["bestmoves"] = bestmoves
        result["bad_stdout"].extend(move_errors)
        result["bad_stdout"].extend(check_uci_stdout(proc.stdout))
        bad_stderr, _ = check_stderr(proc.stderr)
        result["bad_stderr"].extend(bad_stderr)
    except subprocess.TimeoutExpired:
        result["timeout"] = True
        result["bad_stderr"].append("timeout")
    return result


def main() -> int:
    return run_fuzz_suite(
        run_case,
        default_cases=1000,
        default_workers=min(6, os.cpu_count() or 2),
        fail_detail_fn=lambda r: f"lines={r['lines']!r}",
        extra_summary_fn=lambda _results: {"fixture_fens": len(FIXTURE_FENS)},
    )


if __name__ == "__main__":
    sys.exit(main())
