"""Tests for tools/bot/koi-bot.sh contract, matchmaking config, and POSIX behavior."""

from __future__ import annotations

import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401

BOT_SCRIPT = REPO_ROOT / "tools" / "bot" / "koi-bot.sh"


class KoiBotScriptTests(unittest.TestCase):
    def test_script_uses_lf_line_endings_and_strict_mode(self) -> None:
        raw = BOT_SCRIPT.read_bytes()
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"), "koi-bot.sh must start with bash shebang and LF")
        self.assertNotIn(b"\r\n", raw, "koi-bot.sh must use LF line endings for macOS/Linux bash")
        text = raw.decode("utf-8")
        self.assertIn("set -euo pipefail", text)
        self.assertIn("umask 077", text)
        self.assertIn('chmod 600 "$CONFIG"', text)

    def test_matchmaking_defaults_and_config_template_contract(self) -> None:
        text = BOT_SCRIPT.read_text(encoding="utf-8")
        expected_snippets = (
            'MATCHMAKING="${KOI_BOT_MATCHMAKING:-true}"',
            'MATCHMAKING_TIMEOUT="${KOI_BOT_MATCHMAKING_TIMEOUT:-2}"',
            'MATCHMAKING_RATING_DIFF="${KOI_BOT_RATING_DIFF:-200}"',
            'MATCHMAKING_RATING_PREF="${KOI_BOT_RATING_PREFERENCE:-none}"',
            "max_increment: 180",
            "max_base: 10800",
            "bullet_requires_increment: false",
            "    - bullet",
            "    - blitz",
            "    - rapid",
            "    - classical",
            "allow_matchmaking: $MATCHMAKING",
            "challenge_timeout: $MATCHMAKING_TIMEOUT",
            "opponent_rating_difference: $MATCHMAKING_RATING_DIFF",
            'rating_preference: "$MATCHMAKING_RATING_PREF"',
            'challenge_filter: "fine"',
            "  overrides:",
            "    bullet:",
            "    rapid:",
            "    classical:",
            'REPO="nhatquang1701/Koi"',
        )
        for snippet in expected_snippets:
            self.assertIn(snippet, text, f"Missing expected koi-bot.sh snippet: {snippet}")
        self.assertNotIn("- correspondence", text)
        self.assertNotIn("challenge_days:", text)
        self.assertNotIn("Koi-engine", text)

    @unittest.skipUnless(os.name == "posix", "POSIX bash execution checks run on Linux and macOS")
    def test_posix_bash_syntax_help_unknown_command_and_reconfigure(self) -> None:
        syntax = subprocess.run(
            ["bash", "-n", str(BOT_SCRIPT)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        help_proc = subprocess.run(
            ["bash", str(BOT_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
        self.assertIn("koi-bot.sh install", help_proc.stdout)
        self.assertIn("koi-bot.sh reconfigure", help_proc.stdout)

        bad_proc = subprocess.run(
            ["bash", str(BOT_SCRIPT), "not-a-real-subcommand"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("unknown command", bad_proc.stderr)

        with tempfile.TemporaryDirectory(prefix="koi-bot-test-") as tmp:
            bot_home = pathlib.Path(tmp)
            engines_dir = bot_home / "engines"
            engines_dir.mkdir(parents=True)
            (bot_home / "token").write_text("lip_testtoken1234567890\n", encoding="utf-8")
            (engines_dir / "koi.nnue").write_bytes(b"stub-nnue")
            mock_engine = engines_dir / "koi"
            mock_engine.write_text(
                "#!/usr/bin/env bash\n"
                "echo 'id name Koi 2.0.0'\n"
                "echo 'info string build deadbeef1234'\n"
                "echo 'option name Contempt type spin default 0 min 0 max 200'\n"
                "echo 'option name Dynamic Overhead type check default false'\n"
                "echo 'option name Move Overhead type spin default 50 min 0 max 5000'\n"
                "echo 'uciok'\n",
                encoding="utf-8",
            )
            mock_engine.chmod(0o755)

            env = os.environ.copy()
            env["KOI_BOT_HOME"] = str(bot_home)
            env.pop("KOI_BOT_RATING_DIFF", None)
            env.pop("KOI_BOT_MATCHMAKING_TIMEOUT", None)
            env.pop("KOI_BOT_RATING_PREFERENCE", None)
            env.pop("KOI_BOT_MATCHMAKING", None)

            reconf = subprocess.run(
                ["bash", str(BOT_SCRIPT), "reconfigure"],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(reconf.returncode, 0, reconf.stderr)

            config_path = bot_home / "config.yml"
            self.assertTrue(config_path.is_file())
            mode = stat.S_IMODE(config_path.stat().st_mode)
            self.assertEqual(mode, 0o600, f"config.yml must be chmod 600, got {oct(mode)}")

            cfg = config_path.read_text(encoding="utf-8")
            self.assertIn('token: "lip_testtoken1234567890"', cfg)
            self.assertIn("Contempt: 50", cfg)
            self.assertIn("Dynamic Overhead: true", cfg)
            self.assertIn("Move Overhead: 250", cfg)
            self.assertIn(f'EvalFile: "{engines_dir / "koi.nnue"}"', cfg)
            self.assertIn("commit deadbeef1234", cfg)
            self.assertIn("allow_matchmaking: true", cfg)
            self.assertIn("challenge_timeout: 2", cfg)
            self.assertIn("opponent_rating_difference: 200", cfg)
            self.assertIn('rating_preference: "none"', cfg)
            self.assertIn('challenge_filter: "fine"', cfg)
            self.assertIn("max_base: 10800", cfg)
            self.assertIn("max_increment: 180", cfg)
            self.assertIn("  overrides:", cfg)
            self.assertIn("    classical:", cfg)
            self.assertNotIn("- correspondence", cfg)
            self.assertNotIn("challenge_days:", cfg)

            # Verify env overrides apply cleanly.
            env["KOI_BOT_RATING_DIFF"] = "150"
            env["KOI_BOT_MATCHMAKING_TIMEOUT"] = "5"
            env["KOI_BOT_RATING_PREFERENCE"] = "higher"
            reconf2 = subprocess.run(
                ["bash", str(BOT_SCRIPT), "reconfigure"],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(reconf2.returncode, 0, reconf2.stderr)
            cfg2 = config_path.read_text(encoding="utf-8")
            self.assertIn("opponent_rating_difference: 150", cfg2)
            self.assertIn("challenge_timeout: 5", cfg2)
            self.assertIn('rating_preference: "higher"', cfg2)

            sprt_status = subprocess.run(
                ["bash", str(BOT_SCRIPT), "sprt-mode", "status"],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(sprt_status.returncode, 0, sprt_status.stderr)
            self.assertIn("OFF", sprt_status.stdout)


if __name__ == "__main__":
    unittest.main()
