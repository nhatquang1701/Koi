"""Convert Koi label corpora into bulletformat datasets.

Reads the ``FEN;cp;best_move[;result]`` label corpus (side-to-move
centipawns), writes white-relative bullet text rows
``<FEN> | <score> | <result>``, and converts them to ``bulletformat``
``ChessBoard`` binaries with the ``convert`` binary from
``tools/nnue/bullet_train``.

The game result is carried through when the corpus records one (the games
stage writes it as a white-relative ``1.0``/``0.5``/``0.0``); otherwise the
pseudo-result ``0.5`` is written.  How much the result matters is decided by
the trainer's ``--wdl`` weight, which defaults to ``0.5``.

Usage:
    python tools/nnue/to_bullet.py --input artifacts/training/labels.txt \\
        --output-dir artifacts/training/bullet
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MEASUREMENT_DIR = REPO_ROOT / "tools" / "measurement"
if str(MEASUREMENT_DIR) not in sys.path:
    sys.path.insert(0, str(MEASUREMENT_DIR))

import koi_chess as chess  # noqa: E402  (path setup above)
from koi_chess.board import validate_fen_fields  # noqa: E402
import koi_dataset  # noqa: E402  (path setup above)

_WRITE_BATCH_LINES = 4096

DEFAULT_INPUT = REPO_ROOT / "artifacts" / "training" / "labels.txt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "training" / "bullet"
_BINARY_SUFFIX = ".exe" if sys.platform == "win32" else ""
DEFAULT_CONVERT_CANDIDATES = (
    REPO_ROOT / "tools" / "nnue" / "bullet_train" / "target" / "release" / f"convert{_BINARY_SUFFIX}",
    REPO_ROOT / "tools" / "nnue" / "bullet_train" / "target" / "debug" / f"convert{_BINARY_SUFFIX}",
)
PSEUDO_RESULT = "0.5"
RESULT_TOKENS = frozenset({"1.0", "0.5", "0.0"})


class ConversionError(RuntimeError):
    """Raised when the corpus cannot be converted."""


def bullet_text_row(fen: str, side_to_move_white: bool, cp: int, result: str = PSEUDO_RESULT) -> str:
    """Build one white-relative bullet text row."""
    white_cp = cp if side_to_move_white else -cp
    return f"{fen} | {white_cp} | {result}"


def row_result(raw: str) -> str:
    """Return the white-relative result recorded on a corpus row, if any."""
    parts = raw.strip().split(";")
    if len(parts) > 3 and parts[3] in RESULT_TOKENS:
        return parts[3]
    return PSEUDO_RESULT


def validation_stride(val_fraction: float) -> int:
    """Return the row stride that yields approximately ``val_fraction`` validation rows."""
    if val_fraction <= 0.0:
        return 0
    if val_fraction >= 1.0:
        return 1
    return max(2, int(round(1.0 / val_fraction)))


def _paths_alias(first: Path, second: Path) -> bool:
    return os.path.normcase(os.path.abspath(str(first.resolve(strict=False)))) == os.path.normcase(
        os.path.abspath(str(second.resolve(strict=False)))
    )


def convert_labels(
    input_path: Path,
    output_dir: Path,
    val_fraction: float = 0.05,
    limit: int = 0,
    log=print,
) -> tuple[int, int]:
    """Write train/validation bullet text files and return their row counts."""
    if not math.isfinite(val_fraction) or not (0.0 <= val_fraction <= 1.0):
        raise ConversionError(f"val_fraction must be between 0.0 and 1.0, got {val_fraction}")
    if limit < 0:
        raise ConversionError(f"limit must be non-negative, got {limit}")
    if not input_path.is_file():
        raise ConversionError(f"input corpus not found: {input_path}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ConversionError(f"output directory path is not a directory: {output_dir}")
    train_path = output_dir / "train.txt"
    validation_path = output_dir / "validation.txt"
    if _paths_alias(input_path, train_path) or _paths_alias(input_path, validation_path):
        raise ConversionError(
            f"input corpus would be overwritten inside output directory {output_dir}: {input_path}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    stride = validation_stride(val_fraction)
    train_tmp = output_dir / ".train.txt.tmp"
    validation_tmp = output_dir / ".validation.txt.tmp"
    train_count = 0
    validation_count = 0
    accepted = 0
    skipped = 0
    recorded = 0

    max_abs_cp = koi_dataset.MAX_ABS_CP
    train_batch: list[str] = []
    val_batch: list[str] = []

    try:
        with (
            input_path.open("r", encoding="utf-8-sig", errors="replace") as handle,
            train_tmp.open("w", encoding="utf-8", newline="\n") as train_out,
            validation_tmp.open("w", encoding="utf-8", newline="\n") as validation_out,
        ):
            for raw in handle:
                if limit and accepted >= limit:
                    break
                stripped = raw.strip()
                if not stripped:
                    skipped += 1
                    continue
                parts = stripped.split(";")
                if len(parts) < 2:
                    skipped += 1
                    continue
                try:
                    cp = int(parts[1])
                except ValueError:
                    skipped += 1
                    continue
                if abs(cp) > max_abs_cp:
                    skipped += 1
                    continue
                fen_raw = parts[0]
                try:
                    turn, _, is_canonical = validate_fen_fields(fen_raw)
                except ValueError:
                    skipped += 1
                    continue
                if is_canonical:
                    fen_out = " ".join(fen_raw.split())
                else:
                    board = chess.Board(fen_raw)
                    fen_out = board.fen()
                    turn = board.turn
                result = parts[3] if len(parts) > 3 and parts[3] in RESULT_TOKENS else PSEUDO_RESULT
                if result != PSEUDO_RESULT:
                    recorded += 1
                index = accepted
                accepted += 1
                white_cp = cp if turn else -cp
                row = f"{fen_out} | {white_cp} | {result}\n"
                if stride and index % stride == 0:
                    val_batch.append(row)
                    validation_count += 1
                    if len(val_batch) >= _WRITE_BATCH_LINES:
                        validation_out.writelines(val_batch)
                        val_batch.clear()
                else:
                    train_batch.append(row)
                    train_count += 1
                    if len(train_batch) >= _WRITE_BATCH_LINES:
                        train_out.writelines(train_batch)
                        train_batch.clear()
            if train_batch:
                train_out.writelines(train_batch)
            if val_batch:
                validation_out.writelines(val_batch)

        if accepted == 0:
            raise ConversionError(f"no usable rows in {input_path}")

        os.replace(train_tmp, train_path)
        if validation_count:
            os.replace(validation_tmp, validation_path)
        else:
            validation_tmp.unlink(missing_ok=True)
            if validation_path.exists():
                validation_path.unlink()
    except BaseException:
        train_tmp.unlink(missing_ok=True)
        validation_tmp.unlink(missing_ok=True)
        raise

    log(f"to_bullet: wrote {train_count} train rows and {validation_count} validation rows")
    if recorded:
        log(f"to_bullet: carried a game result for {recorded} rows")
    if skipped:
        log(f"to_bullet: skipped {skipped} unusable lines")
    return train_count, validation_count


def find_convert_exe(explicit: Path | None = None) -> Path | None:
    """Locate the bullet_train ``convert`` binary."""
    if explicit is not None:
        return explicit if explicit.is_file() else None
    for candidate in DEFAULT_CONVERT_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def run_converter(convert_exe: Path, text_path: Path, data_path: Path, log=print) -> None:
    """Convert one bullet text file to a ``.data`` binary."""
    run_kwargs: dict[str, int] = {}
    if sys.platform == "win32":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            run_kwargs["creationflags"] = create_no_window
    result = subprocess.run(
        [str(convert_exe), str(text_path), str(data_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **run_kwargs,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise ConversionError(f"convert failed for {text_path.name}: {detail}")
    log(f"to_bullet: converted {data_path} ({data_path.stat().st_size} bytes)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert Koi labels into bulletformat datasets.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="label corpus (FEN;cp;best_move)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="where train/validation files go")
    parser.add_argument("--val-fraction", type=float, default=0.05, help="validation row fraction (0 disables)")
    parser.add_argument("--limit", type=int, default=0, help="cap on accepted rows (0 = all)")
    parser.add_argument("--convert-exe", type=Path, default=None, help="path to the bullet_train convert binary")
    parser.add_argument("--text-only", action="store_true", help="write the bullet text files without converting")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        train_count, validation_count = convert_labels(
            args.input, args.output_dir, args.val_fraction, args.limit
        )
        if args.text_only:
            return 0
        convert_exe = find_convert_exe(args.convert_exe)
        if convert_exe is None:
            raise ConversionError(
                "convert binary not found; build it with "
                "'cargo build --release --bin convert' in tools/nnue/bullet_train "
                "or pass --convert-exe"
            )
        run_converter(convert_exe, args.output_dir / "train.txt", args.output_dir / "train.data")
        if validation_count:
            run_converter(
                convert_exe,
                args.output_dir / "validation.txt",
                args.output_dir / "validation.data",
            )
        return 0
    except ConversionError as error:
        print(f"to_bullet: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"to_bullet: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
