"""Convert Bullet text corpora (``FEN | score | result``) to Koi ``FEN;cp``.

Bullet's text format stores scores from White's perspective
(``tools/nnue/to_bullet.py`` documents the conversion).  Koi's trainer and
engine both treat a corpus score as side-to-move relative, so a
Black-to-move row must have its score negated.  The original v5 official
corpus was built without this flip, which trained the network on
sign-inverted Black-to-move targets and made its evaluations unusable;
``tools/measurement/validate_corpus_perspective.py`` guards against a
repeat.

Use this converter (or the equivalent logic in
``tools/measurement/export_bullet_v5.py``) whenever a Bullet text corpus is
imported for training.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import tempfile

MEASUREMENT_DIR = pathlib.Path(__file__).resolve().parent
if str(MEASUREMENT_DIR) not in sys.path:
    sys.path.insert(0, str(MEASUREMENT_DIR))

# ``koi_chess`` mirrors the python-chess API subset this tool needs and is
# standard-library only, so the converter (and its regression test) run in CI
# and on machines without python-chess installed.
import koi_chess as chess
from koi_chess.board import validate_fen_fields

_WRITE_BATCH_LINES = 4096


def convert_line(line: str) -> str | None:
    """Convert one ``FEN | score | ...`` row to ``FEN;stm_cp``.

    Returns ``None`` for blank or malformed rows.
    """
    line = line.strip()
    if not line:
        return None
    parts = line.split(" | ")
    if len(parts) < 2:
        return None
    try:
        turn, _, _ = validate_fen_fields(parts[0])
        white_cp = int(float(parts[1]))
    except (ValueError, OverflowError):
        return None
    score = white_cp if turn == chess.WHITE else -white_cp
    return f"{parts[0]};{score}"


def _same_path(left: pathlib.Path, right: pathlib.Path) -> bool:
    return os.path.normcase(str(left.expanduser().resolve())) == os.path.normcase(
        str(right.expanduser().resolve())
    )


def convert_file(
    source: pathlib.Path,
    destination: pathlib.Path,
    progress_every: int = 200000,
) -> int:
    """Convert ``source`` into ``destination`` atomically and return the rows written."""
    if not source.exists():
        raise FileNotFoundError(f"input corpus does not exist: {source}")
    if not source.is_file():
        raise ValueError(f"input corpus is not a regular file: {source}")
    if _same_path(source, destination):
        raise ValueError(f"input and output paths must differ: {source}")
    resolved_dst = destination.expanduser().resolve()
    if resolved_dst.exists() and resolved_dst.is_dir():
        raise ValueError(f"output path is a directory: {destination}")
    resolved_dst.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    batch: list[str] = []
    tmp_path: pathlib.Path | None = None
    try:
        with (
            source.open("r", encoding="utf-8-sig", errors="replace") as handle,
            tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=resolved_dst.parent,
                prefix=f".{resolved_dst.name}.",
                suffix=".tmp",
                delete=False,
            ) as output,
        ):
            tmp_path = pathlib.Path(output.name)
            for line in handle:
                converted = convert_line(line)
                if converted is None:
                    continue
                batch.append(converted + "\n")
                written += 1
                if len(batch) >= _WRITE_BATCH_LINES:
                    output.writelines(batch)
                    batch.clear()
                if progress_every > 0 and written % progress_every == 0:
                    print(f"{resolved_dst.name}: {written} rows", flush=True)
            if batch:
                output.writelines(batch)
        os.replace(tmp_path, resolved_dst)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)
    try:
        written = convert_file(args.input, args.output)
    except (OSError, ValueError) as error:
        print(f"convert_bullet_corpus: error: {error}", file=sys.stderr)
        return 2
    print(f"{args.input} -> {args.output}: {written} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
