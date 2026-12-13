from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
REPORT_SCRIPT = REPOSITORY_ROOT / "tools" / "measurement" / "strength_report.py"


def run_report(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REPORT_SCRIPT), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def profile(*, threads: int = 1, include_pv: bool = True) -> dict:
    positions = [
        {
            "id": "positional_01",
            "fen": "4k3/8/8/8/8/2N5/P7/4K3 w - - 0 1",
            "limits": {"depth": 1},
            "hash_mb": 512,
            "hash_state": "cold",
            "threads": threads,
            "speed": 100,
            "score_cp": 20,
            "nodes": 10,
            "qnodes": 4,
            "tt_hits": 1,
            "nps": 1000,
            "elapsed_ms": 14,
            "expected_move": "c3b5",
            "accepted_moves": ["c3b5", "c3d5"],
        },
        {
            "id": "endgame_01",
            "fen": "4k3/8/8/8/8/8/P7/4K3 w - - 0 1",
            "limits": {"depth": 1},
            "hash_mb": 512,
            "hash_state": "cold",
            "threads": threads,
            "speed": 100,
            "score_cp": -10,
            "nodes": 20,
            "qnodes": 8,
            "tt_hits": 2,
            "nps": 2000,
            "elapsed_ms": 16,
            "expected_move": "e1d1",
            "accepted_moves": ["e1d1"],
        },
    ]
    if include_pv:
        positions[0]["pv"] = ["c3b5"]
        positions[1]["pv"] = ["e1f1"]
    return {
        "schema": "koi-bench-profile-v1",
        "engine": "Koi",
        "build": "Koi test",
        "suite": "optional_strength",
        "warm_hash": False,
        "hash_state": "cold",
        "timed": True,
        "hash_mb": 512,
        "threads": threads,
        "speed": 100,
        "positions": positions,
    }


class StrengthReportTests(unittest.TestCase):
    def test_category_aggregation_and_deterministic_output(self):
        with tempfile.TemporaryDirectory(prefix="koi strength report ") as temporary:
            root = Path(temporary)
            profile_path = root / "profile.json"
            first_path = root / "first.json"
            second_path = root / "second.json"
            profile_path.write_text(json.dumps(profile()), encoding="utf-8")

            first = run_report(
                "--profile",
                str(profile_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(first_path),
            )
            second = run_report(
                "--profile",
                str(profile_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(second_path),
            )

            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(first.stdout, "")
            self.assertEqual(first_path.read_bytes(), second_path.read_bytes())
            report = json.loads(first_path.read_text(encoding="utf-8"))

        self.assertEqual(report["schema"], "koi-strength-report-v1")
        self.assertEqual(report["position_count"], 2)
        self.assertEqual(report["expected_move_count"], 2)
        self.assertEqual(report["accepted_count"], 1)
        self.assertEqual(report["mismatch_ids"], ["endgame_01"])
        self.assertEqual(report["categories"]["positional"]["position_count"], 1)
        self.assertEqual(report["categories"]["endgame"]["accepted_count"], 0)
        self.assertEqual(report["total_nodes"], 30)
        self.assertEqual(report["total_qnodes"], 12)

    def test_malformed_json_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="koi strength malformed ") as temporary:
            root = Path(temporary)
            profile_path = root / "broken.json"
            output_path = root / "report.json"
            profile_path.write_text("{not json", encoding="utf-8")
            completed = run_report(
                "--profile",
                str(profile_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("invalid JSON", completed.stderr)

    def test_missing_pv_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="koi strength missing pv ") as temporary:
            root = Path(temporary)
            profile_path = root / "profile.json"
            output_path = root / "report.json"
            profile_path.write_text(json.dumps(profile(include_pv=False)), encoding="utf-8")
            completed = run_report(
                "--profile",
                str(profile_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("pv", completed.stderr)

    def test_mixed_options_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="koi strength mixed ") as temporary:
            root = Path(temporary)
            first_path = root / "first.json"
            second_path = root / "second.json"
            output_path = root / "report.json"
            first_path.write_text(json.dumps(profile()), encoding="utf-8")
            second_path.write_text(json.dumps(profile(threads=2)), encoding="utf-8")
            completed = run_report(
                "--profile",
                str(first_path),
                "--profile",
                str(second_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("threads", completed.stderr)

    def test_empty_pv_counts_as_mismatch_without_crashing(self):
        with tempfile.TemporaryDirectory(prefix="koi strength empty pv ") as temporary:
            root = Path(temporary)
            data = profile()
            data["positions"][0]["pv"] = []
            profile_path = root / "profile.json"
            output_path = root / "report.json"
            profile_path.write_text(json.dumps(data), encoding="utf-8")
            completed = run_report(
                "--profile",
                str(profile_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(report["accepted_count"], 0)
        self.assertEqual(report["mismatch_ids"], ["positional_01", "endgame_01"])

    def test_multi_profile_merge_preserves_hashes_and_explicit_categories(self):
        with tempfile.TemporaryDirectory(prefix="koi strength multi ") as temporary:
            root = Path(temporary)
            first = profile()
            second = profile()
            second["positions"] = [
                {
                    **second["positions"][0],
                    "id": "tactics_01",
                    "category": "custom_tactics",
                    "score_cp": 80,
                    "nodes": 30,
                    "qnodes": 10,
                    "elapsed_ms": 20,
                    "expected_move": "c3d5",
                    "accepted_moves": ["c3d5"],
                    "pv": ["c3d5"],
                }
            ]
            first_path = root / "first.json"
            second_path = root / "second.json"
            output_path = root / "report.json"
            first_path.write_text(json.dumps(first), encoding="utf-8")
            second_path.write_text(json.dumps(second), encoding="utf-8")

            completed = run_report(
                "--profile",
                str(first_path),
                "--profile",
                str(second_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(report["profile_count"], 2)
        self.assertIsInstance(report["profile_sha256"], list)
        self.assertEqual(len(report["profile_sha256"]), 2)
        self.assertNotEqual(report["profile_sha256"][0], report["profile_sha256"][1])
        self.assertEqual(report["position_count"], 3)
        self.assertEqual(report["expected_move_count"], 3)
        self.assertEqual(report["accepted_count"], 2)
        self.assertEqual(report["total_nodes"], 60)
        self.assertEqual(report["total_qnodes"], 22)
        self.assertIn("custom_tactics", report["categories"])
        self.assertEqual(report["categories"]["custom_tactics"]["acceptance_rate"], 1.0)

    def test_duplicate_position_ids_across_profiles_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="koi strength dup ") as temporary:
            root = Path(temporary)
            first_path = root / "first.json"
            second_path = root / "second.json"
            output_path = root / "report.json"
            first_path.write_text(json.dumps(profile()), encoding="utf-8")
            second_path.write_text(json.dumps(profile()), encoding="utf-8")
            completed = run_report(
                "--profile",
                str(first_path),
                "--profile",
                str(second_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("duplicate position id", completed.stderr)

    def test_suite_schema_bool_and_accepted_moves_validation(self):
        with tempfile.TemporaryDirectory(prefix="koi strength invalid ") as temporary:
            root = Path(temporary)
            output_path = root / "report.json"

            wrong_suite = profile()
            wrong_suite["suite"] = "strength"
            wrong_suite_path = root / "wrong_suite.json"
            wrong_suite_path.write_text(json.dumps(wrong_suite), encoding="utf-8")
            res = run_report(
                "--profile",
                str(wrong_suite_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("expected 'optional_strength'", res.stderr)

            bad_schema = profile()
            bad_schema["schema"] = "koi-bench-profile-v99"
            bad_schema_path = root / "bad_schema.json"
            bad_schema_path.write_text(json.dumps(bad_schema), encoding="utf-8")
            res = run_report(
                "--profile",
                str(bad_schema_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("unsupported schema", res.stderr)

            bool_nodes = profile()
            bool_nodes["positions"][0]["nodes"] = True
            bool_nodes_path = root / "bool_nodes.json"
            bool_nodes_path.write_text(json.dumps(bool_nodes), encoding="utf-8")
            res = run_report(
                "--profile",
                str(bool_nodes_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("non-integer nodes", res.stderr)

            bad_accepted = profile()
            bad_accepted["positions"][0]["accepted_moves"] = ["c3b5", ""]
            bad_accepted_path = root / "bad_accepted.json"
            bad_accepted_path.write_text(json.dumps(bad_accepted), encoding="utf-8")
            res = run_report(
                "--profile",
                str(bad_accepted_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("invalid accepted_moves", res.stderr)

    def test_optional_expected_move_and_elapsed_ms_produce_null_rates(self):
        with tempfile.TemporaryDirectory(prefix="koi strength optional ") as temporary:
            root = Path(temporary)
            data = profile()
            for position in data["positions"]:
                position.pop("expected_move", None)
                position.pop("accepted_moves", None)
                position.pop("elapsed_ms", None)
            profile_path = root / "profile.json"
            output_path = root / "report.json"
            profile_path.write_text(json.dumps(data), encoding="utf-8")
            completed = run_report(
                "--profile",
                str(profile_path),
                "--expected-suite",
                "optional_strength",
                "--output",
                str(output_path),
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(report["expected_move_count"], 0)
        self.assertIsNone(report["acceptance_rate"])
        self.assertIsNone(report["mean_elapsed_ms"])
        self.assertEqual(report["mismatch_ids"], [])
        self.assertIsNone(report["categories"]["positional"]["acceptance_rate"])
        self.assertIsNone(report["categories"]["positional"]["mean_elapsed_ms"])

    def test_rejects_directory_paths_and_in_place_profile_overwrite(self):
        with tempfile.TemporaryDirectory(prefix="koi strength paths ") as temporary:
            root = Path(temporary)
            profile_path = root / "profile.json"
            original = json.dumps(profile())
            profile_path.write_text(original, encoding="utf-8")
            dir_path = root / "subdir"
            dir_path.mkdir()

            in_place = run_report(
                "--profile", str(profile_path),
                "--expected-suite", "optional_strength",
                "--output", str(profile_path),
            )
            self.assertNotEqual(in_place.returncode, 0)
            self.assertIn("must not overwrite input profile", in_place.stderr)
            self.assertEqual(profile_path.read_text(encoding="utf-8"), original)

            out_dir = run_report(
                "--profile", str(profile_path),
                "--expected-suite", "optional_strength",
                "--output", str(dir_path),
            )
            self.assertNotEqual(out_dir.returncode, 0)
            self.assertIn("output path is a directory", out_dir.stderr)

            in_dir = run_report(
                "--profile", str(dir_path),
                "--expected-suite", "optional_strength",
                "--output", str(root / "report.json"),
            )
            self.assertNotEqual(in_dir.returncode, 0)
            self.assertIn("profile path is a directory", in_dir.stderr)


if __name__ == "__main__":
    unittest.main()
