#!/usr/bin/env python3
"""Extract every PGN below a directory into a deterministic forensic corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PGN_DIRECTORY = REPOSITORY_ROOT / "tests" / "data" / "games"
ARTIFACT_ROOT = REPOSITORY_ROOT / "artifacts"
SCHEMA = "koi-pgn-forensics-v1"

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.measurement import elo_oracle


class ForensicsError(RuntimeError):
    """An actionable corpus extraction error."""


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _is_inside(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def _require_output_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if _is_inside(resolved, REPOSITORY_ROOT) and not _is_inside(resolved, ARTIFACT_ROOT):
        raise ForensicsError(
            f"generated reports inside the repository must be under artifacts: '{resolved}'"
        )
    if resolved.exists() and resolved.is_dir():
        raise ForensicsError(f"report output path is a directory: '{resolved}'")
    return resolved


def _resolve_pgn_dir(directory: Path) -> Path:
    try:
        resolved = directory.expanduser().resolve(strict=True)
    except OSError as error:
        raise ForensicsError(f"PGN directory is missing: '{directory}'") from error
    if not resolved.is_dir():
        raise ForensicsError(f"PGN directory is not a directory: '{directory}'")
    return resolved


def discover_pgns(directory: Path) -> list[Path]:
    """Return all PGNs below a directory in stable relative-path order."""

    resolved = _resolve_pgn_dir(directory)
    paths = [path for path in resolved.rglob("*") if path.is_file() and path.suffix.lower() == ".pgn"]
    return sorted(paths, key=lambda path: path.relative_to(resolved).as_posix().casefold())


def _canonical_hash(files: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        {"schema": SCHEMA, "files": files},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_corpus_report(directory: Path) -> dict[str, Any]:
    """Read and parse every PGN below ``directory`` without starting an engine."""

    resolved_directory = _resolve_pgn_dir(directory)
    files: list[dict[str, Any]] = []
    game_count = 0
    position_count = 0
    for path in discover_pgns(resolved_directory):
        pgn_text, pgn_bytes = elo_oracle._read_pgn(path)
        games = elo_oracle.extract_games(pgn_text)
        file_game_count = len(games)
        file_position_count = sum(len(game["positions"]) for game in games)
        files.append(
            {
                "path": path.relative_to(resolved_directory).as_posix(),
                "sha256": hashlib.sha256(pgn_bytes).hexdigest(),
                "game_count": file_game_count,
                "position_count": file_position_count,
                "games": games,
            }
        )
        game_count += file_game_count
        position_count += file_position_count

    if not files:
        raise ForensicsError(f"no .pgn files found below '{resolved_directory}'")

    return {
        "schema": SCHEMA,
        "schema_version": 1,
        "created_at": _utc_timestamp(),
        "source": {
            "directory": str(resolved_directory),
            "file_count": len(files),
        },
        "file_count": len(files),
        "game_count": game_count,
        "position_count": position_count,
        "content_sha256": _canonical_hash(files),
        "files": files,
    }


def _default_report_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    return elo_oracle.default_results_directory() / f"pgn-forensics-{timestamp}-{os.getpid()}.json"


def _write_json(path: Path, report: dict[str, Any]) -> None:
    output_path = _require_output_path(path)
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        os.replace(tmp_path, output_path)
        tmp_path = None
    except OSError as error:
        raise ForensicsError(f"unable to write report '{output_path}': {error}") from error
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pgn-dir",
        type=Path,
        default=DEFAULT_PGN_DIRECTORY,
        help="directory to walk recursively for .pgn files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON report path (defaults to repository artifacts/verification)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    output_path = _require_output_path(args.output or _default_report_path())
    report = build_corpus_report(args.pgn_dir)
    _write_json(output_path, report)
    print(f"report {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ForensicsError, elo_oracle.OracleError) as error:
        print(f"pgn_forensics: error: {error}", file=sys.stderr)
        raise SystemExit(2)
