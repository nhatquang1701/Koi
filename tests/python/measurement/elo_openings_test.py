from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(REPOSITORY_ROOT / "tools" / "measurement"))
import koi_chess  # noqa: E402
CORPUS_PATH = REPOSITORY_ROOT / "tests" / "data" / "openings" / "openings-curated-32.txt"
_BINARY_SUFFIX = ".exe" if os.name == "nt" else ""
REPLAY_CANDIDATES = (
    REPOSITORY_ROOT / "build" / "debug" / f"koi-replay{_BINARY_SUFFIX}",
    REPOSITORY_ROOT / "build" / "release" / f"koi-replay{_BINARY_SUFFIX}",
    REPOSITORY_ROOT / "build" / "ci-release" / f"koi-replay{_BINARY_SUFFIX}",
)
REPLAY_TIMEOUT_SECONDS = 10


def read_openings():
    records = []
    for line_number, raw_line in enumerate(CORPUS_PATH.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split("|", 1)]
        if len(fields) != 2 or not fields[0] or not fields[1]:
            raise AssertionError(f"line {line_number} must use 'name | UCI moves' format")
        records.append((fields[0], fields[1].split()))
    return records


def replay_path():
    configured_path = os.environ.get("KOI_REPLAY_PATH")
    if configured_path:
        candidate = Path(configured_path).expanduser()
        if not candidate.is_absolute():
            candidate = REPOSITORY_ROOT / candidate
        if candidate.is_file():
            return candidate
        raise AssertionError(f"KOI_REPLAY_PATH does not point to a file: {candidate}")

    candidates = list(REPLAY_CANDIDATES)
    for build_root in (REPOSITORY_ROOT / "build",):
        if build_root.is_dir():
            candidates.extend(sorted(build_root.rglob(f"koi-replay{_BINARY_SUFFIX}")))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise AssertionError("koi-replay executable not found; build the koi_replay target first")


class EloOpeningCorpusTests(unittest.TestCase):
    def test_corpus_has_32_legal_named_opening_lines(self):
        records = read_openings()
        self.assertEqual(len(records), 32)
        names = [name for name, _moves in records]
        self.assertEqual(len(set(names)), len(names))
        move_sequences = [tuple(moves) for _name, moves in records]
        self.assertEqual(len(set(move_sequences)), len(move_sequences))

        replay = replay_path()
        seen_fens: dict[str, str] = {}
        for name, moves in records:
            try:
                completed = subprocess.run(
                    [str(replay), "startpos", "moves", *moves],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                    timeout=REPLAY_TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired:
                self.fail(f"{name}: koi-replay timed out after {REPLAY_TIMEOUT_SECONDS} seconds")
            self.assertEqual(completed.returncode, 0, f"{name}: {completed.stderr}")
            fields = dict(
                line.split(" ", 1)
                for line in completed.stdout.splitlines()
                if " " in line
            )
            self.assertEqual(fields.get("legal"), "1", f"{name}: {completed.stdout}")
            self.assertEqual(fields.get("result"), "*", f"{name}: opening must be undecided")
            self.assertEqual(
                fields.get("termination"), "ongoing", f"{name}: opening must be ongoing"
            )
            fen = fields.get("fen", "")
            self.assertTrue(fen, f"{name}: koi-replay must report resulting FEN")
            self.assertNotIn(
                fen,
                seen_fens,
                f"{name} transposes into the same opening FEN as {seen_fens.get(fen)}",
            )
            seen_fens[fen] = name

            # Cross-check pure-Python koi_chess rules against C++ koi-replay on every line.
            self.assertGreaterEqual(len(moves), 2, f"{name}: opening must span at least 2 plies")
            board = koi_chess.Board()
            for uci in moves:
                move = koi_chess.Move.from_uci(uci)
                self.assertTrue(board.is_legal(move), f"{name}: koi_chess rejected {uci}")
                board.push(move)
            self.assertEqual(board.fen(), fen, f"{name}: koi_chess FEN disagreed with koi-replay")
            self.assertFalse(board.is_game_over(), f"{name}: koi_chess marked opening terminal")


if __name__ == "__main__":
    unittest.main()
