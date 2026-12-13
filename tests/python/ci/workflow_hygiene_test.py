"""Static hygiene checks for GitHub Actions workflows and MkDocs navigation."""

from __future__ import annotations

import fnmatch
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(REPO_ROOT / "tools" / "docs"))

import prepare_pages  # noqa: E402

WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
MKDOCS_CONFIG = REPO_ROOT / "mkdocs.yml"

EXPECTED_ACTION_PINS = {
    "actions/checkout": "v7",
    "actions/setup-python": "v7",
    "actions/upload-artifact": "v7",
    "actions/download-artifact": "v8",
}


def _extract_job_blocks(text: str) -> dict[str, list[str]]:
    """Return top-level job names under `jobs:` mapped to their indented body lines."""
    lines = text.splitlines()
    jobs: dict[str, list[str]] = {}
    in_jobs = False
    current_job: str | None = None
    for line in lines:
        if re.match(r"^jobs:\s*$", line):
            in_jobs = True
            current_job = None
            continue
        if in_jobs and re.match(r"^[A-Za-z0-9_-]+:", line):
            in_jobs = False
            current_job = None
            continue
        if not in_jobs:
            continue
        job_match = re.match(r"^  ([A-Za-z0-9_-]+):\s*(?:#.*)?$", line)
        if job_match:
            current_job = job_match.group(1)
            jobs[current_job] = []
        elif current_job is not None:
            jobs[current_job].append(line)
    return jobs


class WorkflowAndDocsHygieneTests(unittest.TestCase):
    def test_every_workflow_declares_permissions_concurrency_and_job_timeouts(self) -> None:
        workflow_files = sorted(WORKFLOWS_DIR.glob("*.yml"))
        self.assertGreaterEqual(len(workflow_files), 5, "Expected core GitHub workflow files")

        for wf in workflow_files:
            text = wf.read_text(encoding="utf-8")
            with self.subTest(workflow=wf.name):
                self.assertRegex(text, r"(?m)^permissions:", f"{wf.name} must declare top-level permissions")
                self.assertRegex(text, r"(?m)^concurrency:", f"{wf.name} must declare top-level concurrency")
                self.assertNotIn("Koi-engine", text, f"{wf.name} contains stale Koi-engine repository reference")
                self.assertNotIn("codex/", text, f"{wf.name} contains stale codex/ branch reference")

                jobs = _extract_job_blocks(text)
                self.assertGreater(len(jobs), 0, f"{wf.name} must define at least one job")
                for job_name, body in jobs.items():
                    has_timeout = any(re.match(r"^    timeout-minutes:\s*[0-9]+", line) for line in body)
                    self.assertTrue(
                        has_timeout,
                        f"{wf.name} job '{job_name}' must declare job-level timeout-minutes",
                    )

    def test_every_ctest_junit_output_is_uploaded_by_its_job(self) -> None:
        junit_re = re.compile(r'--output-junit\s+"?([^\s"]+)"?')
        for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
            jobs = _extract_job_blocks(wf.read_text(encoding="utf-8"))
            for job_name, body in jobs.items():
                body_text = "\n".join(body)
                emitted = junit_re.findall(body_text)
                if not emitted:
                    continue
                upload_patterns: list[str] = []
                in_path_block = False
                path_indent = 0
                for line in body:
                    inline_path = re.match(r"^(\s+)path:\s*(\S+)\s*$", line)
                    block_path = re.match(r"^(\s+)path:\s*\|\s*$", line)
                    if block_path:
                        in_path_block = True
                        path_indent = len(block_path.group(1))
                        continue
                    if inline_path:
                        in_path_block = False
                        upload_patterns.append(inline_path.group(2).strip("'\""))
                        continue
                    if in_path_block:
                        if not line.strip():
                            continue
                        indent = len(line) - len(line.lstrip(" "))
                        if indent <= path_indent:
                            in_path_block = False
                        else:
                            upload_patterns.append(line.strip())
                for report_path in emitted:
                    normalized = re.sub(r"%[A-Za-z0-9_]+%|\$\{?[A-Za-z0-9_]+\}?", "1", report_path)
                    with self.subTest(workflow=wf.name, job=job_name, junit=report_path):
                        self.assertTrue(
                            any(fnmatch.fnmatch(normalized, pat) for pat in upload_patterns),
                            f"{wf.name} job '{job_name}' writes JUnit report '{report_path}' "
                            f"not covered by upload-artifact paths {upload_patterns}",
                        )

    def test_github_actions_versions_stay_consistent_across_workflows(self) -> None:
        uses_re = re.compile(r"uses:\s*(actions/[A-Za-z0-9_-]+)@(v[0-9]+)")
        for wf in sorted(WORKFLOWS_DIR.glob("*.yml")):
            text = wf.read_text(encoding="utf-8")
            for action, version in uses_re.findall(text):
                expected = EXPECTED_ACTION_PINS.get(action)
                if expected is not None:
                    self.assertEqual(
                        version,
                        expected,
                        f"{wf.name} uses {action}@{version}, expected @{expected}",
                    )

    def test_mkdocs_nav_targets_resolve_to_staged_docs_and_assets_exist(self) -> None:
        text = MKDOCS_CONFIG.read_text(encoding="utf-8")
        self.assertIn("site_url: https://nhatquang1701.github.io/Koi/", text)
        self.assertIn("repo_url: https://github.com/nhatquang1701/Koi", text)
        self.assertNotIn("Koi-engine", text)

        staged_outputs = {
            prepare_pages.output_path(path).as_posix()
            for path in prepare_pages.tracked_markdown_paths()
        }
        # Map staged output names back to workspace disk paths so uncommitted docs still check cleanly.
        special_sources = {
            "index.md": REPO_ROOT / "docs" / "index.md",
            "repository.md": REPO_ROOT / "README.md",
            "docs/overview.md": REPO_ROOT / "docs" / "README.md",
        }
        in_nav = False
        nav_targets: list[str] = []
        for line in text.splitlines():
            if re.match(r"^nav:\s*$", line):
                in_nav = True
                continue
            if in_nav and re.match(r"^[A-Za-z0-9_-]+:", line):
                break
            if in_nav:
                match = re.search(r":\s*([A-Za-z0-9_./-]+\.md)\s*$", line)
                if match:
                    nav_targets.append(match.group(1))

        self.assertGreaterEqual(len(nav_targets), 10, "Expected populated mkdocs.yml nav entries")
        for target in nav_targets:
            disk_source = special_sources.get(target, REPO_ROOT / target)
            self.assertTrue(
                target in staged_outputs or disk_source.is_file(),
                f"mkdocs.yml nav target '{target}' does not exist in staged docs or workspace",
            )

        for asset_match in re.findall(r"^\s*-\s*(assets/[A-Za-z0-9_./-]+)\s*$", text, re.MULTILINE):
            asset_disk = REPO_ROOT / "docs" / asset_match
            self.assertTrue(asset_disk.is_file(), f"mkdocs.yml asset missing on disk: {asset_disk}")

    def test_cmake_presets_references_and_workflows_are_consistent(self) -> None:
        presets_path = REPO_ROOT / "CMakePresets.json"
        data = json.loads(presets_path.read_text(encoding="utf-8"))
        configure = {entry["name"] for entry in data.get("configurePresets", [])}
        build = {entry["name"] for entry in data.get("buildPresets", [])}
        test = {entry["name"] for entry in data.get("testPresets", [])}
        workflows = data.get("workflowPresets", [])

        self.assertGreaterEqual(len(configure), 10)
        workflow_names = {wf["name"] for wf in workflows}
        self.assertEqual(build, configure, "Every configurePreset must have a matching buildPreset")
        self.assertEqual(test, configure, "Every configurePreset must have a matching testPreset")
        self.assertEqual(workflow_names, configure, "Every configurePreset must have a matching workflowPreset")
        for entry in data.get("configurePresets", []):
            if entry["name"].startswith("windows-"):
                arch = entry.get("architecture", {})
                self.assertEqual(
                    arch.get("value"),
                    "x64",
                    f"Windows configurePreset {entry['name']} must declare x64 external architecture",
                )
                self.assertEqual(
                    arch.get("strategy"),
                    "external",
                    f"Windows configurePreset {entry['name']} must use external architecture strategy with Ninja",
                )
        for entry in data.get("buildPresets", []):
            self.assertIn(entry["configurePreset"], configure, f"buildPreset {entry['name']} references missing configurePreset")
        for entry in data.get("testPresets", []):
            self.assertIn(entry["configurePreset"], configure, f"testPreset {entry['name']} references missing configurePreset")
            if entry["name"] == "windows-asan":
                self.assertIn(
                    "halt_on_error=1",
                    entry.get("environment", {}).get("ASAN_OPTIONS", ""),
                    "windows-asan testPreset must set ASAN_OPTIONS=halt_on_error=1",
                )

        step_tables = {"configure": configure, "build": build, "test": test}
        for wf in workflows:
            steps = wf.get("steps", [])
            self.assertGreaterEqual(len(steps), 2, f"workflowPreset {wf['name']} needs at least 2 steps")
            self.assertEqual(steps[0]["type"], "configure", f"workflowPreset {wf['name']} must start with configure")
            for step in steps:
                table = step_tables.get(step["type"])
                self.assertIsNotNone(table, f"Unknown workflow step type {step['type']}")
                self.assertIn(step["name"], table, f"workflowPreset {wf['name']} references unknown {step['type']} preset {step['name']}")

        cmake_exe = shutil.which("cmake")
        if cmake_exe:
            proc = subprocess.run(
                [cmake_exe, "--list-presets=all"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"cmake --list-presets=all failed:\n{proc.stderr}")
            self.assertIn("Available workflow presets:", proc.stdout)

    def test_all_python_sources_compile_and_declare_future_annotations(self) -> None:
        import ast

        legacy_typing = {"List", "Dict", "Tuple", "Set", "FrozenSet", "Optional", "Union"}
        roots = (REPO_ROOT / "tools", REPO_ROOT / "tests")
        py_files = sorted(
            p
            for root in roots
            for p in root.rglob("*.py")
            if "__pycache__" not in p.parts
        )
        self.assertGreaterEqual(len(py_files), 60)
        for path in py_files:
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(REPO_ROOT).as_posix()
            with self.subTest(file=rel):
                tree = ast.parse(text, filename=str(path))
                self.assertIn("from __future__ import annotations", text)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ExceptHandler):
                        self.assertIsNotNone(
                            node.type, f"{rel}:{node.lineno}: bare except: is forbidden"
                        )
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        defaults = [
                            *node.args.defaults,
                            *(d for d in node.args.kw_defaults if d is not None),
                        ]
                        for default in defaults:
                            self.assertNotIsInstance(
                                default,
                                (ast.List, ast.Dict, ast.Set),
                                f"{rel}:{node.lineno}: mutable default argument in {node.name}()",
                            )
                    elif isinstance(node, ast.Attribute) and node.attr in (
                        "utcnow",
                        "utcfromtimestamp",
                    ):
                        self.fail(
                            f"{rel}:{node.lineno}: deprecated datetime.{node.attr}(); use timezone.utc"
                        )
                    elif isinstance(node, ast.ImportFrom) and node.module == "typing":
                        bad = [a.name for a in node.names if a.name in legacy_typing]
                        self.assertEqual(
                            bad,
                            [],
                            f"{rel}:{node.lineno}: use PEP 585/604 built-in types instead of typing.{bad}",
                        )
                    elif isinstance(node, ast.Call):
                        kw = {k.arg: k.value for k in node.keywords if k.arg}
                        if (
                            isinstance(node.func, ast.Attribute)
                            and isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "subprocess"
                            and node.func.attr == "run"
                        ):
                            self.assertIn(
                                "check",
                                kw,
                                f"{rel}:{node.lineno}: subprocess.run() must specify explicit check=",
                            )
                        if (
                            isinstance(node.func, ast.Attribute)
                            and isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "os"
                            and node.func.attr in ("system", "popen")
                        ):
                            self.fail(
                                f"{rel}:{node.lineno}: os.{node.func.attr}() is forbidden; use subprocess.run()"
                            )
                        if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                            self.fail(
                                f"{rel}:{node.lineno}: dynamic {node.func.id}() is forbidden in tools/tests"
                            )
                        if (
                            isinstance(node.func, ast.Attribute)
                            and isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "yaml"
                            and node.func.attr == "load"
                        ):
                            self.fail(
                                f"{rel}:{node.lineno}: unsafe yaml.load(); use yaml.safe_load()"
                            )
                        if (
                            isinstance(node.func, ast.Attribute)
                            and node.func.attr in ("run", "check_output", "check_call", "Popen")
                        ):
                            self.assertNotIn(
                                "universal_newlines",
                                kw,
                                f"{rel}:{node.lineno}: use text=True instead of legacy universal_newlines=",
                            )
                            if "text" in kw:
                                self.assertIn(
                                    "encoding",
                                    kw,
                                    f"{rel}:{node.lineno}: subprocess.{node.func.attr}(text=True) must specify encoding=",
                                )
                        elif isinstance(node.func, ast.Attribute) and node.func.attr in (
                            "read_text",
                            "write_text",
                        ):
                            self.assertIn(
                                "encoding",
                                kw,
                                f"{rel}:{node.lineno}: {node.func.attr}() must specify encoding=",
                            )
                            if rel.startswith("tools/") and node.func.attr == "write_text":
                                self.assertIn(
                                    "newline",
                                    kw,
                                    f"{rel}:{node.lineno}: tools write_text() must specify newline='\\n' for cross-platform LF",
                                )
                        elif (
                            rel.startswith("tools/")
                            and isinstance(node.func, ast.Attribute)
                            and node.func.attr == "NamedTemporaryFile"
                        ):
                            mode_node = kw.get("mode")
                            mode = (
                                mode_node.value
                                if isinstance(mode_node, ast.Constant)
                                and isinstance(mode_node.value, str)
                                else "w+b"
                            )
                            if "b" not in mode:
                                self.assertIn(
                                    "encoding",
                                    kw,
                                    f"{rel}:{node.lineno}: text-mode NamedTemporaryFile() must specify encoding=",
                                )
                                self.assertIn(
                                    "newline",
                                    kw,
                                    f"{rel}:{node.lineno}: text-mode NamedTemporaryFile() must specify newline='\\n' for cross-platform LF",
                                )
                        elif (
                            rel.startswith("tools/")
                            and isinstance(node.func, ast.Attribute)
                            and node.func.attr == "fdopen"
                        ):
                            mode_node = kw.get("mode")
                            if mode_node is None and len(node.args) >= 2:
                                mode_node = node.args[1]
                            mode = (
                                mode_node.value
                                if isinstance(mode_node, ast.Constant)
                                and isinstance(mode_node.value, str)
                                else "r"
                            )
                            if "b" not in mode:
                                self.assertIn(
                                    "encoding",
                                    kw,
                                    f"{rel}:{node.lineno}: text-mode os.fdopen({mode!r}) must specify encoding=",
                                )
                                if any(c in mode for c in ("w", "a", "x")):
                                    self.assertIn(
                                        "newline",
                                        kw,
                                        f"{rel}:{node.lineno}: text-mode writer os.fdopen({mode!r}) must specify newline='\\n' for cross-platform LF",
                                    )
                        elif (isinstance(node.func, ast.Name) and node.func.id == "open") or (
                            isinstance(node.func, ast.Attribute) and node.func.attr == "open"
                        ):
                            mode_node = kw.get("mode")
                            if mode_node is None:
                                if isinstance(node.func, ast.Name) and len(node.args) >= 2:
                                    mode_node = node.args[1]
                                elif isinstance(node.func, ast.Attribute) and len(node.args) >= 1:
                                    mode_node = node.args[0]
                            mode = (
                                mode_node.value
                                if isinstance(mode_node, ast.Constant)
                                and isinstance(mode_node.value, str)
                                else ""
                            )
                            if "b" not in mode:
                                self.assertIn(
                                    "encoding",
                                    kw,
                                    f"{rel}:{node.lineno}: text-mode open() must specify encoding=",
                                )
                                if rel.startswith("tools/") and any(c in mode for c in ("w", "a", "x")):
                                    self.assertIn(
                                        "newline",
                                        kw,
                                        f"{rel}:{node.lineno}: text-mode writer open({mode!r}) must specify newline='\\n' for cross-platform LF",
                                    )

    def test_release_workflows_enforce_warnings_as_errors_and_sha256_validation(self) -> None:
        for name in ("release.yml", "release-candidate-games.yml"):
            text = (WORKFLOWS_DIR / name).read_text(encoding="utf-8")
            with self.subTest(workflow=name):
                self.assertIn("-DKOI_WARNINGS_AS_ERRORS=ON", text)
                self.assertIn("^[0-9a-f]{64}$", text)

    def test_all_shell_scripts_use_lf_bash_strict_mode_and_pass_syntax_check(self) -> None:
        shell_scripts = sorted((REPO_ROOT / "tools").rglob("*.sh"))
        self.assertGreaterEqual(len(shell_scripts), 3)
        for script in shell_scripts:
            rel = script.relative_to(REPO_ROOT).as_posix()
            raw = script.read_bytes()
            with self.subTest(script=rel):
                self.assertTrue(
                    raw.startswith(b"#!/usr/bin/env bash\n"),
                    f"{rel} must start with #!/usr/bin/env bash and LF",
                )
                self.assertNotIn(b"\r\n", raw, f"{rel} must use LF line endings")
                self.assertIn("set -euo pipefail", raw.decode("utf-8"))
                if os.name == "posix":
                    proc = subprocess.run(
                        ["bash", "-n", str(script)],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, f"bash -n failed for {rel}: {proc.stderr}")

    def test_active_documentation_relative_markdown_links_resolve(self) -> None:
        doc_files = [
            *sorted(REPO_ROOT.glob("*.md")),
            *sorted((REPO_ROOT / "docs").glob("*.md")),
            *sorted((REPO_ROOT / "docs" / "releases").glob("*.md")),
            REPO_ROOT / "tools" / "README.md",
            REPO_ROOT / "tests" / "README.md",
        ]
        link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
        for doc in doc_files:
            if not doc.is_file() or doc.name == "AGENTS.md":
                continue
            text = doc.read_text(encoding="utf-8")
            # Strip fenced code blocks and inline code spans before scanning links.
            cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
            cleaned = re.sub(r"`[^`\n]+`", "", cleaned)
            # docs/index.md is staged to the site root (index.md) by prepare_pages.py.
            base_dir = REPO_ROOT if doc == (REPO_ROOT / "docs" / "index.md") else doc.parent
            rel_doc = doc.relative_to(REPO_ROOT).as_posix()
            for match in link_re.finditer(cleaned):
                target = match.group(1).strip().split()[0]
                if target.startswith(("http://", "https://", "mailto:", "#", "file://")):
                    continue
                path_part = target.split("#", 1)[0]
                if not path_part:
                    continue
                resolved = (base_dir / path_part).resolve()
                with self.subTest(doc=rel_doc, link=target):
                    self.assertTrue(
                        resolved.exists(),
                        f"{rel_doc} links to missing relative path '{target}' (resolved {resolved})",
                    )


if __name__ == "__main__":
    unittest.main()
