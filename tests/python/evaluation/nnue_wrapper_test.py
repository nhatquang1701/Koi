from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401

TRAIN_WRAPPER = ROOT / "tools" / "measurement" / "train_nnue.py"
EXPORT_WRAPPER = ROOT / "tools" / "measurement" / "export_nnue.py"
STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def run_wrapper(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        check=False,
    )


class NnueWrapperTest(unittest.TestCase):
    def test_training_wrapper_exposes_the_koi_nnue_cli(self):
        result = run_wrapper(TRAIN_WRAPPER, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--output-network", result.stdout)
        self.assertIn("--backend", result.stdout)

    def test_export_wrapper_exposes_the_same_versioned_cli(self):
        result = run_wrapper(EXPORT_WRAPPER, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--output-network", result.stdout)
        self.assertIn("--manifest", result.stdout)

    def test_train_and_export_wrappers_produce_identical_deterministic_containers(self):
        with tempfile.TemporaryDirectory(prefix="koi-nnue-wrap-") as tmp:
            root = Path(tmp)
            train_csv = root / "train.csv"
            val_csv = root / "val.csv"
            holdout_csv = root / "holdout.csv"
            train_csv.write_text(f"fen,result\n{STARTPOS},1-0\n", encoding="utf-8")
            val_csv.write_text(f"{STARTPOS} | draw\n", encoding="utf-8")
            holdout_csv.write_text(f"{STARTPOS}\t0-1\n", encoding="utf-8")

            manifest = root / "splits.json"
            manifest.write_text(
                json.dumps(
                    {
                        "splits": {
                            "train": "train.csv",
                            "validation": "val.csv",
                            "holdout": "holdout.csv",
                        }
                    }
                ),
                encoding="utf-8",
            )

            train_net = root / "out" / "from_train.nnue"
            export_net = root / "out" / "from_export.nnue"
            export_meta = root / "out" / "custom_meta.json"

            train_res = run_wrapper(
                TRAIN_WRAPPER,
                "--train",
                str(train_csv),
                "--validation",
                str(val_csv),
                "--holdout",
                str(holdout_csv),
                "--seed",
                "13",
                "--backend",
                "auto",
                "--device",
                "auto",
                "--output-network",
                str(train_net),
            )
            self.assertEqual(train_res.returncode, 0, train_res.stderr)

            export_res = run_wrapper(
                EXPORT_WRAPPER,
                "--manifest",
                str(manifest),
                "--seed",
                "13",
                "--backend",
                "synthetic",
                "--output-network",
                str(export_net),
                "--output-metadata",
                str(export_meta),
            )
            self.assertEqual(export_res.returncode, 0, export_res.stderr)

            train_bytes = train_net.read_bytes()
            export_bytes = export_net.read_bytes()
            self.assertTrue(train_bytes.startswith(b"KOI-NNUE"))
            self.assertEqual(train_bytes, export_bytes)

            default_meta = train_net.with_suffix(".nnue.json")
            self.assertTrue(default_meta.is_file())
            train_meta_doc = json.loads(default_meta.read_text(encoding="utf-8"))
            export_meta_doc = json.loads(export_meta.read_text(encoding="utf-8"))

            expected_sha = hashlib.sha256(train_bytes).hexdigest()
            for doc in (train_meta_doc, export_meta_doc):
                self.assertEqual(doc["schema"], "koi-nnue-training-metadata-v1")
                self.assertEqual(doc["format_version"], 2)
                self.assertEqual(doc["backend"], "synthetic")
                self.assertEqual(doc["device"], "cpu")
                self.assertEqual(doc["seed"], 13)
                self.assertEqual(doc["split_counts"], {"train": 1, "validation": 1, "holdout": 1})
                self.assertEqual(doc["network_sha256"], expected_sha)
            self.assertEqual(train_meta_doc["payload_sha256"], export_meta_doc["payload_sha256"])

    def test_wrappers_reject_conflicting_or_incomplete_split_arguments_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="koi-nnue-wrap-err-") as tmp:
            root = Path(tmp)
            split = root / "train.csv"
            split.write_text(f"{STARTPOS},1-0\n", encoding="utf-8")
            bad_manifest = root / "incomplete.json"
            bad_manifest.write_text(json.dumps({"train": "train.csv"}), encoding="utf-8")
            out_net = root / "should_not_exist.nnue"

            cases = [
                (
                    TRAIN_WRAPPER,
                    ["--train", str(split), "--output-network", str(out_net)],
                    "requires --manifest or all three split",
                ),
                (
                    EXPORT_WRAPPER,
                    ["--manifest", str(bad_manifest), "--train", str(split), "--output-network", str(out_net)],
                    "--manifest cannot be combined",
                ),
                (
                    EXPORT_WRAPPER,
                    ["--manifest", str(bad_manifest), "--output-network", str(out_net)],
                    "must contain train, validation, and holdout",
                ),
            ]
            for script, args, expected_error in cases:
                res = run_wrapper(script, *args)
                self.assertEqual(res.returncode, 2, res.stdout)
                self.assertIn(expected_error, res.stderr)
                self.assertNotIn("Traceback", res.stderr)
            self.assertFalse(out_net.exists())


if __name__ == "__main__":
    unittest.main()
