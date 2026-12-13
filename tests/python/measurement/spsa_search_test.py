from __future__ import annotations

import contextlib
import io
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
            self.assertEqual(loaded_names := [entry.name for entry in loaded],
                             [entry.name for entry in spsa_search.DEFAULT_PARAMETERS])
            self.assertEqual(len(loaded_names), len(spsa_search.DEFAULT_PARAMETERS))

    def test_manifest_validation_rejects_bad_schema_duplicates_ranges_steps_and_groups(self):
        base_entry = {
            "name": "p1",
            "path": "src/koi/detail/search_constants.hpp",
            "pattern": r"kRazorMarginPerDepthSquared = (\d+)",
            "value": 120,
            "minimum": 60,
            "maximum": 220,
            "step": 8,
        }
        bad_docs = [
            ("wrong_schema", {"schema": "wrong-v1", "parameters": [base_entry]}, "manifest schema"),
            ("empty_params", {"schema": spsa_search.MANIFEST_SCHEMA, "parameters": []}, "non-empty parameters"),
            ("dup_name", {"schema": spsa_search.MANIFEST_SCHEMA, "parameters": [base_entry, base_entry]}, "duplicate parameter"),
            ("empty_range", {"schema": spsa_search.MANIFEST_SCHEMA, "parameters": [{**base_entry, "minimum": 200, "maximum": 100}]}, "empty range"),
            ("outside_range", {"schema": spsa_search.MANIFEST_SCHEMA, "parameters": [{**base_entry, "value": 999}]}, "outside its range"),
            ("zero_step", {"schema": spsa_search.MANIFEST_SCHEMA, "parameters": [{**base_entry, "step": 0}]}, "positive step"),
            ("empty_name", {"schema": spsa_search.MANIFEST_SCHEMA, "parameters": [{**base_entry, "name": "   "}]}, "non-empty"),
            ("bool_value", {"schema": spsa_search.MANIFEST_SCHEMA, "parameters": [{**base_entry, "value": True}]}, "malformed parameter"),
            ("invalid_regex", {"schema": spsa_search.MANIFEST_SCHEMA, "parameters": [{**base_entry, "pattern": r"[unclosed"}]}, "invalid regex"),
            ("no_capture_group", {"schema": spsa_search.MANIFEST_SCHEMA, "parameters": [{**base_entry, "pattern": r"no_group"}]}, "exactly one capture group"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            for label, doc, pattern in bad_docs:
                path = tmp / f"{label}.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                with self.subTest(label=label), self.assertRaisesRegex(spsa_search.TuningError, pattern):
                    spsa_search.load_manifest(path)

        for bad_regex in (r"no_group_here", r"two (\d+) groups (\d+)"):
            param = spsa_search.Parameter("bad", "x.hpp", bad_regex, 5, 0, 10, 1)
            with self.assertRaisesRegex(spsa_search.TuningError, "exactly one capture group"):
                spsa_search._compiled(param)
        with self.assertRaisesRegex(spsa_search.TuningError, "invalid regex"):
            spsa_search._compiled(spsa_search.Parameter("bad", "x.hpp", r"[unclosed", 5, 0, 10, 1))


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

    def test_non_dry_run_updates_theta_and_cli_emit_and_stage_final_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            manifest_path = tmp / "manifest.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc_emit = spsa_search.main(["--emit-default-manifest", str(manifest_path)])
            self.assertEqual(rc_emit, 0)
            self.assertTrue(manifest_path.is_file())

            # Synthetic runner that rewards larger razor_margin_per_depth_squared values.
            runner_script = tmp / "score_runner.py"
            runner_script.write_text(
                "import json, pathlib, sys\n"
                "d = pathlib.Path(sys.argv[1])\n"
                "params = json.loads((d / 'parameters.json').read_text(encoding='utf-8'))\n"
                "val = params['razor_margin_per_depth_squared']\n"
                "score = min(1.0, max(0.0, (val - 60) / 160.0))\n"
                "(d / 'score.json').write_text(json.dumps({'score': score}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            report_path = tmp / "report.json"
            staging = tmp / "staging"
            params = list(spsa_search.DEFAULT_PARAMETERS[:1])
            with contextlib.redirect_stdout(io.StringIO()):
                result = spsa_search.run(
                    root=ROOT,
                    parameters=params,
                    staging_root=staging,
                    runner=f'"{sys.executable}" "{runner_script}" "{{dir}}"',
                    iterations=2,
                    games=4,
                    seed=7,
                    a0=20.0,
                    alpha=0.5,
                    a_bar=1.0,
                    report_path=report_path,
                    dry_run=False,
                )
            self.assertEqual(len(result["iterations"]), 2)
            self.assertGreater(result["final"]["razor_margin_per_depth_squared"], params[0].value)

            final_dir = tmp / "final_staged"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_stage = spsa_search.main([
                    "--root", str(ROOT),
                    "--stage-final", str(report_path), str(final_dir),
                ])
            self.assertEqual(rc_stage, 0)
            staged_header = (final_dir / "src/koi/detail/search_constants.hpp").read_text(encoding="utf-8")
            self.assertIn(
                f"kRazorMarginPerDepthSquared = {result['final']['razor_margin_per_depth_squared']}",
                staged_header,
            )

            bad_report = tmp / "bad_report.json"
            bad_report.write_text('{"parameters": "not-a-list"}', encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc_bad = spsa_search.main([
                    "--root", str(ROOT),
                    "--stage-final", str(bad_report), str(tmp / "unused"),
                ])
            self.assertEqual(rc_bad, 1)
            self.assertIn("spsa stage-final failed", stderr.getvalue())

            # --emit-default-manifest targeting an existing directory fails cleanly with exit 1.
            emit_err = io.StringIO()
            with contextlib.redirect_stderr(emit_err):
                rc_dir = spsa_search.main(["--emit-default-manifest", str(tmp)])
            self.assertEqual(rc_dir, 1)
            self.assertIn("spsa emit-default-manifest failed", emit_err.getvalue())

            # --stage-final rejects non-integer final values and malformed report parameters.
            bad_theta = tmp / "bad_theta.json"
            bad_theta.write_text(
                json.dumps({
                    "parameters": [spsa_search.default_manifest()["parameters"][0]],
                    "final": {"razor_margin_per_depth_squared": True},
                }),
                encoding="utf-8",
            )
            theta_err = io.StringIO()
            with contextlib.redirect_stderr(theta_err):
                rc_theta = spsa_search.main([
                    "--root", str(ROOT),
                    "--stage-final", str(bad_theta), str(tmp / "unused2"),
                ])
            self.assertEqual(rc_theta, 1)
            self.assertIn("must be an integer", theta_err.getvalue())

    def test_run_and_stage_final_guard_existing_file_or_dir_paths_and_shell_scripts(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            existing_file = tmp / "existing-file"
            existing_file.write_text("occupied", encoding="utf-8")
            existing_dir = tmp / "existing-dir"
            existing_dir.mkdir()

            with self.assertRaises(spsa_search.TuningError) as staging_err:
                spsa_search.run(
                    root=ROOT,
                    parameters=list(spsa_search.DEFAULT_PARAMETERS[:1]),
                    staging_root=existing_file,
                    runner="",
                    iterations=1,
                    games=2,
                    seed=1,
                    a0=2.0,
                    alpha=0.602,
                    a_bar=10.0,
                    report_path=tmp / "report.json",
                    dry_run=True,
                )
            self.assertIn("regular file", str(staging_err.exception))

            with self.assertRaises(spsa_search.TuningError) as report_err:
                spsa_search.run(
                    root=ROOT,
                    parameters=list(spsa_search.DEFAULT_PARAMETERS[:1]),
                    staging_root=tmp / "staging",
                    runner="",
                    iterations=1,
                    games=2,
                    seed=1,
                    a0=2.0,
                    alpha=0.602,
                    a_bar=10.0,
                    report_path=existing_dir,
                    dry_run=True,
                )
            self.assertIn("existing directory", str(report_err.exception))

            with self.assertRaises(spsa_search.TuningError) as final_err:
                spsa_search.stage_final(
                    ROOT,
                    list(spsa_search.DEFAULT_PARAMETERS[:1]),
                    {"final": {"razor_margin_per_depth_squared": 120}},
                    existing_file,
                )
            self.assertIn("regular file", str(final_err.exception))

        # Shell helper scripts must retain LF endings, bash shebang, and strict mode.
        for rel_script in ("tools/measurement/spsa_runner.sh", "tools/build/launch_gate_macos.sh"):
            script_path = ROOT / rel_script
            raw = script_path.read_bytes()
            self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"), rel_script)
            self.assertNotIn(b"\r\n", raw, f"{rel_script} must use LF line endings")
            self.assertIn("set -euo pipefail", raw.decode("utf-8"))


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
