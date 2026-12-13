"""Shared UCI output validation and worker-pool harness for reliability fuzzers."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "support"))
from unittest_progress import format_progress_eta  # noqa: E402

BESTMOVE_RE = re.compile(
    r"bestmove ([a-h][1-8][a-h][1-8][nbrq]?|0000)( ponder [a-h][1-8][a-h][1-8][nbrq]?)?"
)


def windows_creationflags() -> dict[str, int]:
    if sys.platform != "win32":
        return {}
    flag = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flag} if flag else {}


def _same_path(first: Path, second: Path) -> bool:
    try:
        resolved_first = first.resolve(strict=False)
        resolved_second = second.resolve(strict=False)
    except OSError:
        resolved_first = first
        resolved_second = second
    return os.path.normcase(os.path.abspath(str(resolved_first))) == os.path.normcase(
        os.path.abspath(str(resolved_second))
    )


def _write_text_atomic(path: Path, text: str) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def load_fixture_lines(path: Path) -> list[str]:
    try:
        return [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except OSError:
        return []


def is_valid_uci_stdout_line(line: str) -> bool:
    return (
        not line
        or line.startswith("id ")
        or line.startswith("option name ")
        or line.startswith("info ")
        or line in ("uciok", "readyok")
        or line.startswith("bestmove ")
    )


def check_bestmoves(stdout: str, *, exact_one: bool) -> tuple[list[str], list[str]]:
    bestmoves = [line for line in stdout.splitlines() if line.startswith("bestmove ")]
    errors: list[str] = []
    if exact_one:
        if len(bestmoves) != 1:
            errors.append(f"expected exactly one bestmove, got {bestmoves}")
    elif not bestmoves:
        errors.append("expected at least one bestmove")
    for move in bestmoves:
        if not BESTMOVE_RE.fullmatch(move):
            errors.append(f"invalid bestmove: {move!r}")
    return bestmoves, errors


def check_uci_stdout(
    stdout: str, extra_validator: Callable[[str], bool] | None = None
) -> list[str]:
    errors: list[str] = []
    for line in stdout.splitlines():
        if not line:
            continue
        if is_valid_uci_stdout_line(line):
            continue
        if extra_validator is not None and extra_validator(line):
            continue
        errors.append(f"non-UCI stdout: {line!r}")
    return errors


def check_stderr(stderr: str) -> tuple[list[str], bool]:
    bad_stderr: list[str] = []
    saw_position_error = False
    for line in stderr.splitlines():
        if not line:
            continue
        if line.startswith("UCI position error:"):
            saw_position_error = True
        else:
            bad_stderr.append(line)
    return bad_stderr, saw_position_error


def run_fuzz_suite(
    run_case_fn: Callable[[dict], dict],
    *,
    default_cases: int,
    default_workers: int,
    fail_detail_fn: Callable[[dict], str],
    extra_summary_fn: Callable[[list[dict]], dict] | None = None,
    count_nonzero_exits: bool = True,
    summary_fail_keys: tuple[str, ...] = (
        "timeouts",
        "nonzero_exits",
        "unexpected_stderr",
        "bad_stdout",
    ),
    progress_step_cap: int = 25,
    argv: list[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--cases", type=int, default=default_cases)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.cases < 1:
        print(f"fuzz suite: --cases must be >= 1, got {args.cases}", file=sys.stderr)
        return 2
    engine_path = Path(args.engine)
    if not engine_path.is_file():
        print(f"fuzz suite: engine executable not found: {engine_path}", file=sys.stderr)
        return 2
    out_path = Path(args.out)
    if out_path.exists() and not out_path.is_file():
        print(f"fuzz suite: --out path is not a regular file: {out_path}", file=sys.stderr)
        return 2
    if _same_path(engine_path, out_path):
        print(f"fuzz suite: --out must not overwrite --engine: {out_path}", file=sys.stderr)
        return 2
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"fuzz suite: cannot create output directory for {out_path}: {exc}", file=sys.stderr)
        return 2

    engine = str(engine_path.resolve())
    configs = [{"case": case, "engine": engine} for case in range(args.cases)]
    results: list[dict] = []
    step = max(1, min(progress_step_cap, args.cases // 5))
    started = time.monotonic()

    with mp.Pool(processes=max(1, args.workers)) as pool:
        for done, result in enumerate(pool.imap_unordered(run_case_fn, configs), 1):
            results.append(result)
            if result["timeout"] or result["bad_stderr"] or result["bad_stdout"]:
                print(
                    f"FAIL case {result['case']}: {fail_detail_fn(result)} "
                    f"stderr={result['bad_stderr'][:2]} stdout={result['bad_stdout'][:2]}",
                    flush=True,
                )
            if done % step == 0 or done == args.cases:
                pct = (done * 100) // max(1, args.cases)
                eta = format_progress_eta(done, args.cases, time.monotonic() - started)
                print(f"progress {done}/{args.cases} ({pct}%) | {eta}", flush=True)

    summary: dict = {
        "engine": engine,
        "cases": args.cases,
        "timeouts": sum(1 for r in results if r["timeout"]),
    }
    if count_nonzero_exits:
        summary["nonzero_exits"] = sum(
            1 for r in results if r["exit"] not in (0, None)
        )
    summary["unexpected_stderr"] = sum(1 for r in results if r["bad_stderr"])
    summary["bad_stdout"] = sum(1 for r in results if r["bad_stdout"])
    if extra_summary_fn is not None:
        summary.update(extra_summary_fn(results))
    summary["results_file"] = str(out_path)

    try:
        _write_text_atomic(
            out_path,
            json.dumps({"summary": summary, "results": results}, indent=2) + "\n",
        )
    except OSError as exc:
        print(f"fuzz suite: cannot write output report {out_path}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0 if not any(summary.get(key) for key in summary_fail_keys) else 2
