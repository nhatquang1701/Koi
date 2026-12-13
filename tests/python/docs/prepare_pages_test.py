"""Tests for the MkDocs tracked-documentation staging tool."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import unittest
from pathlib import PurePosixPath

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401

SCRIPT_PATH = ROOT / "tools" / "docs" / "prepare_pages.py"


def _load_prepare_pages():
    spec = importlib.util.spec_from_file_location("prepare_pages", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreparePagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_prepare_pages()

    def test_output_path_mappings(self) -> None:
        self.assertEqual(
            self.mod.output_path(PurePosixPath("docs/index.md")),
            PurePosixPath("index.md"),
        )
        self.assertEqual(
            self.mod.output_path(PurePosixPath("README.md")),
            PurePosixPath("repository.md"),
        )
        self.assertEqual(
            self.mod.output_path(PurePosixPath("docs/README.md")),
            PurePosixPath("docs/overview.md"),
        )
        self.assertEqual(
            self.mod.output_path(PurePosixPath("docs/CLI.md")),
            PurePosixPath("docs/CLI.md"),
        )

    def test_split_destination_and_external_detection(self) -> None:
        self.assertEqual(self.mod.split_destination("CLI.md"), ("CLI.md", ""))
        self.assertEqual(
            self.mod.split_destination("CLI.md#options"),
            ("CLI.md", "#options"),
        )
        self.assertEqual(
            self.mod.split_destination("<docs/CLI.md#usage>"),
            ("docs/CLI.md", "#usage"),
        )
        self.assertEqual(
            self.mod.split_destination("<docs/CLI.md>"),
            ("docs/CLI.md", ""),
        )
        self.assertEqual(
            self.mod.split_destination('docs/CLI.md "Title"'),
            ("docs/CLI.md", ' "Title"'),
        )
        self.assertEqual(
            self.mod.split_destination('docs/CLI.md#options "CLI Docs"'),
            ("docs/CLI.md", '#options "CLI Docs"'),
        )
        self.assertEqual(self.mod.split_destination("  CLI.md  "), ("CLI.md", ""))
        for url in ("#anchor", "/root", "http://a", "https://b", "mailto:x@y", "data:text/plain"):
            self.assertTrue(self.mod.is_external(url), url)
        for rel in ("docs/CLI.md", "../README.md", "CMakeLists.txt"):
            self.assertFalse(self.mod.is_external(rel), rel)

    def test_rewrite_links_handles_corpus_omitted_tracked_and_external_targets(self) -> None:
        source_to_output = {
            PurePosixPath("docs/index.md"): PurePosixPath("index.md"),
            PurePosixPath("README.md"): PurePosixPath("repository.md"),
            PurePosixPath("docs/README.md"): PurePosixPath("docs/overview.md"),
            PurePosixPath("docs/CLI.md"): PurePosixPath("docs/CLI.md"),
        }
        repo_paths = {
            *source_to_output.keys(),
            PurePosixPath("CMakeLists.txt"),
            PurePosixPath("LICENSE"),
        }
        sample = (
            "[Home](index.md)\n"
            "[CLI](CLI.md#flags)\n"
            "[Repo](../README.md#top)\n"
            "[Overview](README.md)\n"
            "[Build](../CMakeLists.txt)\n"
            "[Web](https://example.com/koi)\n"
            "[Anchor](#section)\n"
            "[Escape](../../outside.md)\n"
            "[Missing](does-not-exist-in-repo.md)\n"
            "[UntrackedDisk](../mkdocs.yml)\n"
            "![Logo](assets/logo.svg)\n"
        )
        rewritten = self.mod.rewrite_links(
            sample,
            PurePosixPath("docs/index.md"),
            PurePosixPath("index.md"),
            source_to_output,
            repo_paths,
        )
        self.assertIn("[Home](index.md)", rewritten)
        self.assertIn("[CLI](docs/CLI.md#flags)", rewritten)
        self.assertIn("[Repo](repository.md#top)", rewritten)
        self.assertIn("[Overview](docs/overview.md)", rewritten)
        self.assertIn(
            f"[Build]({self.mod.REPOSITORY_URL}/blob/{self.mod.BRANCH}/CMakeLists.txt)",
            rewritten,
        )
        self.assertIn("[Web](https://example.com/koi)", rewritten)
        self.assertIn("[Anchor](#section)", rewritten)
        self.assertIn("[Escape](../../outside.md)", rewritten)
        self.assertIn("[Missing](does-not-exist-in-repo.md)", rewritten)
        # Existing disk files omitted from repository_paths degrade to plain text.
        self.assertIn("\nUntrackedDisk\n", rewritten)
        self.assertNotIn("mkdocs.yml", rewritten)
        # Image links (![...](...)) are deliberately untouched by the negative lookbehind.
        self.assertIn("![Logo](assets/logo.svg)", rewritten)

    def test_github_url_encodes_blob_tree_and_special_characters(self) -> None:
        self.assertEqual(
            self.mod.github_url(PurePosixPath("tools/build/my script.ps1"), False, "#L10"),
            f"{self.mod.REPOSITORY_URL}/blob/{self.mod.BRANCH}/tools/build/my%20script.ps1#L10",
        )
        self.assertEqual(
            self.mod.github_url(PurePosixPath("tools/measurement"), True, ""),
            f"{self.mod.REPOSITORY_URL}/tree/{self.mod.BRANCH}/tools/measurement",
        )

    def test_rewrite_links_preserves_unmapped_same_location_relative_links_and_directory_targets(self) -> None:
        source_to_output = {
            PurePosixPath("docs/CLI.md"): PurePosixPath("docs/CLI.md"),
            PurePosixPath("docs/USER_GUIDE.md"): PurePosixPath("docs/USER_GUIDE.md"),
        }
        repo_paths = {
            *source_to_output.keys(),
            PurePosixPath("tools"),
        }
        sample = "[Guide](USER_GUIDE.md#install)\n[Tools](../tools)\n"
        rewritten = self.mod.rewrite_links(
            sample,
            PurePosixPath("docs/CLI.md"),
            PurePosixPath("docs/CLI.md"),
            source_to_output,
            repo_paths,
        )
        self.assertIn("[Guide](USER_GUIDE.md#install)", rewritten)
        self.assertIn(
            f"[Tools]({self.mod.REPOSITORY_URL}/tree/{self.mod.BRANCH}/tools)",
            rewritten,
        )

    def test_refuses_unsafe_output_directories(self) -> None:
        for unsafe in (ROOT, ROOT.parent, ROOT / "docs", ROOT / "build"):
            with self.assertRaisesRegex(RuntimeError, "Refusing to clear unsafe output directory"):
                self.mod.main(["--output", str(unsafe)])
        with tempfile.TemporaryDirectory(prefix="koi-pages-file-") as tmpdir:
            regular_file = pathlib.Path(tmpdir) / "existing.txt"
            regular_file.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Refusing to overwrite non-directory"):
                self.mod.main(["--output", str(regular_file)])
            self.assertEqual(regular_file.read_text(encoding="utf-8"), "keep")

    def test_stages_tracked_docs_into_temporary_output_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="koi-pages-test-") as tmpdir:
            out = pathlib.Path(tmpdir) / "staged"
            rc = self.mod.main(["--output", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue((out / "index.md").is_file())
            self.assertTrue((out / "repository.md").is_file())
            self.assertTrue((out / "docs" / "overview.md").is_file())
            self.assertTrue((out / "docs" / "CLI.md").is_file())
            self.assertTrue((out / "docs" / "CODEBASE_WALKTHROUGH.md").is_file())
            self.assertTrue((out / "docs" / "VERSIONING.md").is_file())
            # Static assets under docs/assets/ must be copied under assets/.
            for asset in self.mod.tracked_asset_paths():
                staged_asset = out.joinpath(*asset.relative_to("docs").parts)
                self.assertTrue(staged_asset.is_file(), f"Missing staged asset {staged_asset}")
            # Re-staging over an existing directory removes stale files cleanly.
            stale = out / "stale-file.md"
            stale.write_text("stale", encoding="utf-8")
            self.assertEqual(self.mod.main(["--output", str(out)]), 0)
            self.assertFalse(stale.exists())
            # Excluded trees must never leak into the staged site.
            self.assertFalse((out / "AGENTS.md").exists())
            self.assertFalse((out / "third_party").exists())
            self.assertFalse((out / "artifacts").exists())


if __name__ == "__main__":
    unittest.main()
