"""Unit tests for shared Python test-support helpers."""

from __future__ import annotations

import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import temp_paths  # noqa: E402
import unittest_progress  # noqa: E402


class TempPathsTests(unittest.TestCase):
    def test_redirects_repo_internal_temp_under_artifacts_and_cleans_up(self) -> None:
        repo_temp = REPO_ROOT / "build" / "tmp"
        with mock.patch.object(tempfile, "gettempdir", return_value=str(repo_temp)):
            with temp_paths.external_temp_directory(prefix="koi-support-unit-") as path:
                resolved = path.resolve()
                self.assertTrue(resolved.is_dir())
                self.assertTrue(temp_paths._is_inside(resolved, temp_paths.ARTIFACT_ROOT))
                self.assertTrue(path.name.startswith("koi-support-unit-"))
                marker = path / "probe.txt"
                marker.write_text("ok", encoding="utf-8")
                self.assertTrue(marker.is_file())
            self.assertFalse(resolved.exists())

    def test_uses_ambient_temp_directly_when_outside_repo(self) -> None:
        with tempfile.TemporaryDirectory() as outer:
            outer_path = Path(outer).resolve()
            if temp_paths._is_inside(outer_path, temp_paths.REPOSITORY_ROOT):
                # Under a repo-local TEMP, verify the artifacts-inside-repo passthrough branch instead.
                artifacts_temp = temp_paths.ARTIFACT_ROOT / ".tmp-tests"
                artifacts_temp.mkdir(parents=True, exist_ok=True)
                with mock.patch.object(
                    tempfile, "gettempdir", return_value=str(artifacts_temp)
                ):
                    with temp_paths.external_temp_directory(prefix="koi-art-") as path:
                        self.assertTrue(path.is_dir())
                        self.assertTrue(
                            temp_paths._is_inside(path.resolve(), artifacts_temp.resolve())
                        )
                return

            with mock.patch.object(
                tempfile, "gettempdir", return_value=str(outer_path)
            ):
                with temp_paths.external_temp_directory(prefix="koi-ext-") as path:
                    resolved = path.resolve()
                    self.assertTrue(resolved.is_dir())
                    self.assertFalse(
                        temp_paths._is_inside(resolved, temp_paths.REPOSITORY_ROOT)
                    )
                self.assertFalse(resolved.exists())


class UnittestProgressTests(unittest.TestCase):
    def test_format_duration_covers_all_scales_and_non_finite_values(self) -> None:
        self.assertEqual(unittest_progress.format_duration(0.0), "0.0s")
        self.assertEqual(unittest_progress.format_duration(9.94), "9.9s")
        self.assertEqual(unittest_progress.format_duration(10.0), "10s")
        self.assertEqual(unittest_progress.format_duration(59.4), "59s")
        self.assertEqual(unittest_progress.format_duration(60.0), "1m00s")
        self.assertEqual(unittest_progress.format_duration(125.0), "2m05s")
        self.assertEqual(unittest_progress.format_duration(3660.0), "1h01m")
        self.assertEqual(unittest_progress.format_duration(90060.0), "1d01h01m")
        for bad in (-0.1, math.nan, math.inf, -math.inf):
            self.assertEqual(unittest_progress.format_duration(bad), "n/a")

    def test_estimate_linear_eta_and_progress_string(self) -> None:
        self.assertEqual(unittest_progress.estimate_linear_eta(0, 0, 5.0), (None, "n/a"))
        self.assertEqual(unittest_progress.estimate_linear_eta(5, 5, 2.0), (0.0, "0.0s"))
        self.assertEqual(
            unittest_progress.estimate_linear_eta(0, 10, 2.0), (None, "calculating")
        )
        self.assertEqual(
            unittest_progress.estimate_linear_eta(2, 10, 0.0), (None, "calculating")
        )
        self.assertEqual(
            unittest_progress.estimate_linear_eta(2, 10, math.nan), (None, "calculating")
        )

        rem, text = unittest_progress.estimate_linear_eta(2, 10, 4.0)
        self.assertAlmostEqual(rem or 0.0, 16.0, places=6)
        self.assertEqual(text, "~16s")

        self.assertEqual(
            unittest_progress.format_progress_eta(2, 10, 4.0),
            "elapsed 4.0s | eta ~16s",
        )
        self.assertEqual(
            unittest_progress.format_progress_eta(0, 5, -1.0),
            "elapsed 0.0s | eta calculating",
        )

    def test_progress_runner_emits_indexed_prefixes_and_install_is_idempotent(self) -> None:
        unittest_progress.install_unittest_progress()

        class _Sample(unittest.TestCase):
            def test_one(self) -> None:
                self.assertTrue(True)

            def test_two(self) -> None:
                self.assertTrue(True)

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_Sample)
        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        result = runner.run(suite)
        output = stream.getvalue()
        self.assertTrue(result.wasSuccessful())
        self.assertIn("[1/2] ", output)
        self.assertIn("[2/2 | eta ", output)


if __name__ == "__main__":
    unittest.main()
