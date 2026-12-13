"""Unit tests for tools/measurement/gigabase_extract.py."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(REPO_ROOT / "tools" / "measurement"))

import gigabase_extract as ge  # noqa: E402

SCRIPT = REPO_ROOT / "tools" / "measurement" / "gigabase_extract.py"


def _create_games_db(path: Path, rows: list[tuple[int, str, str]]) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE games (game_id INTEGER PRIMARY KEY, pgn TEXT, result TEXT)"
        )
        conn.executemany(
            "INSERT INTO games (game_id, pgn, result) VALUES (?, ?, ?)", rows
        )
        conn.commit()
    finally:
        conn.close()


@contextlib.contextmanager
def _manifest_output_dir(root: Path, name: str):
    candidate = root / name
    resolved = candidate.resolve()
    if ge._is_inside(resolved, ge.REPOSITORY_ROOT) and not ge._is_inside(
        resolved, ge.ARTIFACT_ROOT
    ):
        ge.ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=ge.ARTIFACT_ROOT, prefix=f"gigabase-test-{name}-"
        ) as artifact_tmp:
            yield Path(artifact_tmp)
        return
    yield candidate


class GigaBaseExtractUnitTests(unittest.TestCase):
    def test_pgn_noise_stripping_and_position_counting(self) -> None:
        pgn = (
            '[Event "Sample"]\n'
            '[Result "1-0"]\n\n'
            "1. e4 {center control} e5 (1... c5 2. Nf3 (2. c3 d5)) "
            "2. Nf3! $1 Nc6 ; line comment ignored\n"
            "3. Bb5 a6 1-0\n"
        )
        self.assertEqual(ge.count_pgn_positions(pgn), 6)
        self.assertEqual(ge.count_pgn_positions('[Result "*"]\n*'), 0)
        self.assertEqual(ge._header_result(pgn), "1-0")
        self.assertEqual(ge._record_stratum(None, pgn), "1-0")
        self.assertEqual(ge._record_stratum("invalid", "1. e4 e5"), "unknown")

    def test_largest_remainder_allocation_and_split_counts(self) -> None:
        alloc = ge._largest_remainder_allocation({"1-0": 5, "0-1": 3, "1/2-1/2": 2}, 7)
        self.assertEqual(sum(alloc.values()), 7)
        self.assertEqual(alloc, {"1-0": 4, "0-1": 2, "1/2-1/2": 1})
        self.assertEqual(ge._largest_remainder_allocation({"1-0": 5}, 0), {"1-0": 0})
        self.assertEqual(ge._largest_remainder_allocation({}, 5), {})

        for count in (0, 1, 2, 3, 7, 10, 20, 100):
            counts = ge._split_counts(count)
            self.assertEqual(sum(counts.values()), count)
            self.assertEqual(set(counts.keys()), {"train", "validation", "holdout"})
        self.assertEqual(ge._split_counts(20), {"train": 14, "validation": 3, "holdout": 3})

    def test_read_only_sampling_deduplication_decoding_and_manifests(self) -> None:
        rows = [
            (1, '[Event "A"]\n[Result "1-0"]\n1. e4 e5 2. Nf3 Nc6 1-0', "1-0"),
            # Exact same mainline and result with different source id & tag: must deduplicate.
            (2, '[Event "Dup"]\n[Result "1-0"]\n1. e4 e5 2. Nf3 Nc6 1-0', "1-0"),
            (3, '[Result "0-1"]\n1. d4 d5 2. c4 e6 0-1', "0-1"),
            (4, '[Result "1/2-1/2"]\n1. c4 c5 2. Nc3 Nc6 1/2-1/2', "1/2-1/2"),
            (5, '[Result "1-0"]\n1. f3 e5 2. g4 Qh4# 0-1', "0-1"),
            (6, '[Result "1-0"]\n1. e4 c5 2. Nf3 d6 1-0', "1-0"),
            (7, '[Result "1/2-1/2"]\n1. Nf3 Nf6 2. g3 g6 1/2-1/2', "1/2-1/2"),
            # Illegal move triggers non-fatal fallback without aborting extraction.
            (8, '[Result "1-0"]\n1. e4 e5 2. Qh8 1-0', "1-0"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "gigabase.sqlite"
            _create_games_db(db_path, rows)
            before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()

            first = ge.sample_database(db_path, seed=42, max_games=10, max_positions=100)
            second = ge.sample_database(db_path, seed=42, max_games=10, max_positions=100)

            self.assertEqual(hashlib.sha256(db_path.read_bytes()).hexdigest(), before_sha)
            self.assertEqual(
                first["sampling"]["content_sha256"], second["sampling"]["content_sha256"]
            )
            self.assertTrue(first["source"]["read_only"])
            self.assertTrue(first["source"]["query_only"])
            self.assertEqual(first["source"]["table"], "games")
            self.assertEqual(first["sampling"]["scanned_games"], 8)
            self.assertEqual(first["sampling"]["deduplicated_games"], 7)
            self.assertEqual(first["sampling"]["selected_games"], 7)
            self.assertEqual(
                sum(first["sampling"]["split_counts"].values()),
                first["sampling"]["selected_games"],
            )

            statuses = {rec["source_id"]: rec["decode"]["status"] for rec in first["records"]}
            self.assertEqual(statuses["1"], "decoded")
            self.assertEqual(statuses["8"], "fallback")
            rec1 = next(rec for rec in first["records"] if rec["source_id"] == "1")
            self.assertEqual(rec1["legal_position_count"], 4)
            self.assertEqual(rec1["positions"][0]["actual_move_uci"], "e2e4")
            self.assertEqual(rec1["positions"][0]["actual_move_san"], "e4")

            with _manifest_output_dir(root, "manifests") as out_dir:
                paths = ge.write_manifests(first, out_dir)
                self.assertEqual(set(paths.keys()), {"train", "validation", "holdout", "summary"})
                summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
                self.assertEqual(summary["schema"], ge.SCHEMA)
                for split in ("train", "validation", "holdout"):
                    split_doc = json.loads(paths[split].read_text(encoding="utf-8"))
                    self.assertEqual(
                        split_doc["content_sha256"], summary["splits"][split]["content_sha256"]
                    )
                    self.assertEqual(
                        split_doc["record_count"], summary["splits"][split]["record_count"]
                    )

    def test_fen_table_and_custom_column_selection_and_position_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "positions.sqlite"
            conn = sqlite3.connect(db_path)
            try:
                conn.execute(
                    "CREATE TABLE custom_boards (uid TEXT, fen TEXT, outcome TEXT)"
                )
                conn.executemany(
                    "INSERT INTO custom_boards (uid, fen, outcome) VALUES (?, ?, ?)",
                    [
                        ("b1", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "1-0"),
                        ("b2", "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1", "0-1"),
                        ("b3", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "1/2-1/2"),
                    ],
                )
                conn.commit()
            finally:
                conn.close()

            sample = ge.sample_database(
                db_path,
                seed=7,
                max_games=3,
                max_positions=2,
                table="custom_boards",
                id_column="uid",
                result_column="outcome",
            )
            self.assertEqual(sample["source"]["table"], "custom_boards")
            self.assertEqual(sample["sampling"]["selected_games"], 2)
            self.assertEqual(sample["sampling"]["selected_legal_positions"], 2)
            self.assertTrue(
                all(rec["decode"]["status"] == "decoded" for rec in sample["records"])
            )

    def test_error_guards_and_cli_exit_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_db = root / "not-sqlite.db"
            bad_db.write_text("plain text, not sqlite", encoding="utf-8")
            with self.assertRaisesRegex(ge.GigaBaseError, "inspect GigaBase schema|readable SQLite"):
                ge.sample_database(bad_db)

            with self.assertRaisesRegex(ge.GigaBaseError, "missing"):
                ge.sample_database(root / "absent.sqlite")

            with self.assertRaisesRegex(ge.GigaBaseError, "max games"):
                ge.sample_database(bad_db, max_games=0)
            with self.assertRaisesRegex(ge.GigaBaseError, "max positions"):
                ge.sample_database(bad_db, max_positions=0)

            # Writing inside repository root outside artifacts/ must be rejected.
            with self.assertRaisesRegex(ge.GigaBaseError, "under artifacts"):
                ge._require_output_directory(REPO_ROOT / "docs" / "unsafe-output")

            # Valid DB with missing explicit table/column fails cleanly.
            db_path = root / "ok.sqlite"
            _create_games_db(db_path, [(1, "1. e4 e5 1-0", "1-0")])
            with self.assertRaisesRegex(ge.GigaBaseError, "table is missing"):
                ge.sample_database(db_path, table="no_such_table")
            with self.assertRaisesRegex(ge.GigaBaseError, "no PGN column"):
                ge.sample_database(db_path, pgn_column="no_such_col")

            # CLI subprocess succeeds on valid DB and reports exit 2 cleanly on missing DB.
            with _manifest_output_dir(root, "cli-out") as out_dir:
                ok_proc = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT),
                        "--database",
                        str(db_path),
                        "--output-dir",
                        str(out_dir),
                        "--max-games",
                        "1",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(ok_proc.returncode, 0, ok_proc.stderr)
                self.assertIn("summary ", ok_proc.stdout)
                self.assertTrue((out_dir / "summary.json").is_file())

                err_proc = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT),
                        "--database",
                        str(root / "missing.sqlite"),
                        "--output-dir",
                        str(out_dir),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(err_proc.returncode, 2)
                self.assertIn("gigabase_extract: error:", err_proc.stderr)
                self.assertNotIn("Traceback", err_proc.stderr)


if __name__ == "__main__":
    unittest.main()
