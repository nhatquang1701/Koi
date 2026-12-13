from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from tools.measurement import spsa_search


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401


class DefaultManifestTest(unittest.TestCase):
    def test_every_default_pattern_matches_exactly_once(self):
        for parameter in spsa_search.DEFAULT_PARAMETERS:
            with self.subTest(parameter=parameter.name):
                text = (ROOT / parameter.path).read_text(encoding="utf-8")
                pattern = spsa_search._compiled(parameter)
                self.assertEqual(len(pattern.findall(text)), 1)
                match = pattern.search(text)
                self.assertEqual(int(match.group(1)), parameter.value)

    def test_manifest_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(spsa_search.default_manifest()), encoding="utf-8")
            loaded = spsa_search.load_manifest(path)
        self.assertEqual([entry.name for entry in loaded],
                         [entry.name for entry in spsa_search.DEFAULT_PARAMETERS])


class StagingTest(unittest.TestCase):
    def test_stage_variant_rewrites_only_touched_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "variant"
            values = {parameter.name: parameter.value
                      for parameter in spsa_search.DEFAULT_PARAMETERS}
            with self.assertRaises(spsa_search.TuningError):
                # An out-of-range value is rejected before any file is written.
                spsa_search.stage_variant(
                    ROOT, spsa_search.DEFAULT_PARAMETERS,
                    {**values, "razor_margin_per_depth_squared": 9999}, output)
            self.assertFalse(output.exists())
            spsa_search.stage_variant(
                ROOT, spsa_search.DEFAULT_PARAMETERS,
                {**values, "razor_margin_per_depth_squared": 150}, output)
            staged = (output / "src/koi/detail/search_constants.hpp").read_text(
                encoding="utf-8")
            self.assertIn("kRazorMarginPerDepthSquared = 150", staged)
            self.assertFalse((output / "src/koi/nnue.cpp").exists())

    def test_apply_values_rejects_ambiguous_patterns(self):
        parameter = spsa_search.Parameter(
            "ambiguous", "x.hpp", r"value = (\d+)", 5, 0, 10, 1)
        with self.assertRaises(spsa_search.TuningError):
            spsa_search.apply_values("value = 5\nvalue = 6\n", parameter, 7)

    def test_stage_variant_and_manifest_reject_escaping_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            output = tmp / "variant"
            for bad_path in ("../escape.hpp", "/abs/path.hpp", ""):
                parameter = spsa_search.Parameter(
                    "escaped", bad_path, r"value = (\d+)", 5, 0, 10, 1)
                with self.subTest(bad_path=bad_path), self.assertRaises(spsa_search.TuningError):
                    spsa_search.stage_variant(ROOT, [parameter], {"escaped": 5}, output)
                manifest_path = tmp / "bad-manifest.json"
                manifest_path.write_text(
                    json.dumps({
                        "schema": spsa_search.MANIFEST_SCHEMA,
                        "parameters": [{
                            "name": "escaped",
                            "path": bad_path,
                            "pattern": r"value = (\d+)",
                            "value": 5,
                            "minimum": 0,
                            "maximum": 10,
                            "step": 1,
                        }],
                    }),
                    encoding="utf-8",
                )
                with self.subTest(manifest_bad_path=bad_path), self.assertRaises(spsa_search.TuningError):
                    spsa_search.load_manifest(manifest_path)

    def test_spsa_step_rejects_nonfinite_inputs(self):
        parameters = [
            spsa_search.Parameter("first", "x.hpp", r"(\d+)", 10, 0, 100, 2),
        ]
        for kwargs in (
            {"score_plus": float("nan"), "score_minus": 0.5, "coefficient": 1.0},
            {"score_plus": 0.5, "score_minus": float("inf"), "coefficient": 1.0},
            {"score_plus": 0.5, "score_minus": 0.5, "coefficient": float("nan")},
        ):
            with self.subTest(**kwargs), self.assertRaises(spsa_search.TuningError):
                spsa_search.spsa_step({"first": 10}, parameters, {"first": 1}, **kwargs)


class UpdateTest(unittest.TestCase):
    def test_positive_gradient_raises_values(self):
        parameters = [
            spsa_search.Parameter("first", "x.hpp", r"(\d+)", 10, 0, 100, 2),
            spsa_search.Parameter("second", "x.hpp", r"(\d+)", 10, 0, 100, 2),
        ]
        updated = spsa_search.spsa_step(
            {"first": 10, "second": 10}, parameters,
            {"first": 1, "second": -1}, 0.60, 0.40, coefficient=50.0)
        self.assertEqual(updated["first"], 20)
        self.assertEqual(updated["second"], 0)

    def test_update_clamps_to_the_declared_range(self):
        parameters = [
            spsa_search.Parameter("first", "x.hpp", r"(\d+)", 99, 0, 100, 2),
        ]
        updated = spsa_search.spsa_step(
            {"first": 99}, parameters, {"first": 1}, 1.0, 0.0, coefficient=100.0)
        self.assertEqual(updated["first"], 100)


class DryRunTest(unittest.TestCase):
    def test_dry_run_stages_one_iteration_without_a_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            staging = Path(directory) / "staging"
            report = Path(directory) / "report.json"
            result = spsa_search.run(
                root=ROOT,
                parameters=list(spsa_search.DEFAULT_PARAMETERS),
                staging_root=staging,
                runner="",
                iterations=1,
                games=10,
                seed=1,
                a0=2.0,
                alpha=0.602,
                a_bar=10.0,
                report_path=report,
                dry_run=True,
            )
            self.assertTrue(result["iterations"][0]["dry_run"])
            self.assertNotIn("__dir", result["iterations"][0]["plus"])
            self.assertNotIn("__dir", result["iterations"][0]["minus"])
            self.assertTrue((staging / "iter000-plus").is_dir())
            self.assertTrue((staging / "iter000-minus").is_dir())
            self.assertTrue(report.is_file())
            self.assertNotIn("best", result)
            final = result["final"]
            self.assertEqual(set(final), {p.name for p in spsa_search.DEFAULT_PARAMETERS})
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["final"], final)

    def test_stage_final_stages_the_report_theta(self):
        with tempfile.TemporaryDirectory() as directory:
            staging = Path(directory) / "staging"
            report = Path(directory) / "report.json"
            result = spsa_search.run(
                root=ROOT,
                parameters=list(spsa_search.DEFAULT_PARAMETERS),
                staging_root=staging,
                runner="",
                iterations=1,
                games=10,
                seed=1,
                a0=2.0,
                alpha=0.602,
                a_bar=10.0,
                report_path=report,
                dry_run=True,
            )
            out = Path(directory) / "final"
            spsa_search.stage_final(ROOT, list(spsa_search.DEFAULT_PARAMETERS),
                                    result, out)
            header = (out / "src/koi/detail/search_constants.hpp").read_text(encoding="utf-8")
            self.assertIn("kRazorMarginPerDepthSquared = 120", header)

    def test_run_rejects_nonpositive_iterations_or_games(self):
        with tempfile.TemporaryDirectory() as directory:
            for kwargs in (
                {"iterations": 0, "games": 10, "a0": 2.0, "alpha": 0.602, "a_bar": 10.0},
                {"iterations": 1, "games": 0, "a0": 2.0, "alpha": 0.602, "a_bar": 10.0},
                {"iterations": 1, "games": 10, "a0": 0.0, "alpha": 0.602, "a_bar": 10.0},
                {"iterations": 1, "games": 10, "a0": float("nan"), "alpha": 0.602, "a_bar": 10.0},
                {"iterations": 1, "games": 10, "a0": 2.0, "alpha": 0.602, "a_bar": 0.0},
                {"iterations": 1, "games": 10, "a0": 2.0, "alpha": 0.602, "a_bar": -1.0},
                {"iterations": 1, "games": 10, "a0": 2.0, "alpha": -0.1, "a_bar": 10.0},
                {"iterations": 1, "games": 10, "a0": 2.0, "alpha": float("inf"), "a_bar": 10.0},
            ):
                with self.subTest(**kwargs), self.assertRaises(spsa_search.TuningError):
                    spsa_search.run(
                        root=ROOT,
                        parameters=list(spsa_search.DEFAULT_PARAMETERS),
                        staging_root=Path(directory) / "staging",
                        runner="",
                        seed=1,
                        report_path=Path(directory) / "report.json",
                        dry_run=True,
                        **kwargs,
                    )

    def test_run_rejects_nonfinite_runner_score(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            runner_script = tmp / "emit_nan.py"
            runner_script.write_text(
                "import pathlib, sys\n"
                "(pathlib.Path(sys.argv[1]) / 'score.json').write_text('{\"score\": NaN}', encoding='utf-8')\n",
                encoding="utf-8",
            )
            with self.assertRaises(spsa_search.TuningError):
                spsa_search.run(
                    root=ROOT,
                    parameters=list(spsa_search.DEFAULT_PARAMETERS[:1]),
                    staging_root=tmp / "staging",
                    runner=f'"{sys.executable}" "{runner_script}" "{{dir}}"',
                    iterations=1,
                    games=2,
                    seed=1,
                    a0=2.0,
                    alpha=0.602,
                    a_bar=10.0,
                    report_path=tmp / "report.json",
                    dry_run=False,
                )


class EtaSupportTest(unittest.TestCase):
    def test_duration_and_linear_eta_formatting(self):
        self.assertEqual(unittest_progress.format_duration(0.0), "0.0s")
        self.assertEqual(unittest_progress.format_duration(12.4), "12s")
        self.assertEqual(unittest_progress.format_duration(65.0), "1m05s")
        self.assertEqual(unittest_progress.format_duration(3720.0), "1h02m")
        self.assertEqual(unittest_progress.format_duration(90060.0), "1d01h01m")
        self.assertEqual(unittest_progress.format_duration(-1.0), "n/a")
        self.assertEqual(unittest_progress.format_duration(float("nan")), "n/a")

        self.assertEqual(unittest_progress.estimate_linear_eta(0, 10, 5.0), (None, "calculating"))
        self.assertEqual(unittest_progress.estimate_linear_eta(10, 10, 5.0), (0.0, "0.0s"))
        rem, text = unittest_progress.estimate_linear_eta(25, 100, 10.0)
        self.assertAlmostEqual(rem, 30.0)
        self.assertEqual(text, "~30s")
        self.assertEqual(
            unittest_progress.format_progress_eta(25, 100, 10.0),
            "elapsed 10s | eta ~30s",
        )


if __name__ == "__main__":
    unittest.main()
