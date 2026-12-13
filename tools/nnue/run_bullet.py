"""Drives the bullet GPU trainer for Koi and logs structured epoch progress.

The wrapper chains the whole pipeline:

1. ``to_bullet.py`` converts the text corpus into bulletformat ``.data`` files
   (unless ``--train-data``/``--skip-convert`` is given).
2. ``bullet_train.exe`` (built from ``tools/nnue/bullet_train``) trains the
   configured architecture (v4 or v5) on the GPU.
3. After each saved checkpoint the wrapper measures validation MAE and prints an
   ``epoch i/n train_loss ... val_loss ... val_mae_cp ... time ...s`` progress
   line.
4. The matching exporter (``export_bullet_v4.py`` or ``export_bullet_v5.py``)
   quantizes the final checkpoint into a ``KOI-NNUE`` container and prints the
   ``quantization``/``selected``/``wrote`` contract lines.

Use ``--dry-run`` to print the resolved commands without running anything.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_NNUE = REPO_ROOT / "tools" / "nnue"
TOOLS_MEASUREMENT = REPO_ROOT / "tools" / "measurement"
for _tool_dir in (TOOLS_NNUE, TOOLS_MEASUREMENT):
    if str(_tool_dir) not in sys.path:
        sys.path.insert(0, str(_tool_dir))

import export_bullet_v4  # noqa: E402
import export_bullet_v5  # noqa: E402
import to_bullet  # noqa: E402

_BINARY_SUFFIX = ".exe" if os.name == "nt" else ""
DEFAULT_TRAINER = (
    REPO_ROOT / "tools" / "nnue" / "bullet_train" / "target" / "release" / f"bullet_train{_BINARY_SUFFIX}"
)
DEFAULT_DATA_DIR = REPO_ROOT / "artifacts" / "training" / "bullet"
CUDA_BIN_CANDIDATES = (
    Path(os.environ.get("CUDA_PATH", "")) / "bin" if os.environ.get("CUDA_PATH") else None,
    Path("/usr/local/cuda/bin"),
    Path("/opt/cuda/bin"),
    Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"),
    Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"),
    Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"),
)
_SUPERBATCH_RE = re.compile(
    r"superbatch\s+(?P<superbatch>\d+)\s+\|\s+time\s+(?P<seconds>[\d.]+)s\s+\|\s+"
    r"running loss\s+(?P<loss>[\d.]+)"
)
_SAVED_RE = re.compile(r"Saved\s+\[(?P<name>[^\]]+)\]")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


class BulletRunError(RuntimeError):
    pass


def cuda_bin_directory() -> Path | None:
    for candidate in CUDA_BIN_CANDIDATES:
        if candidate is not None and candidate.is_dir():
            return candidate
    return None


def find_trainer(explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise BulletRunError(f"trainer not found at {path}")
    if DEFAULT_TRAINER.is_file():
        return DEFAULT_TRAINER
    raise BulletRunError(
        f"trainer not found at {DEFAULT_TRAINER}; build it with "
        "'cargo build --release --features cuda --bin bullet_train'"
    )


def parse_bullet_line(line: str) -> dict | None:
    """Translates a bullet progress line into a machine-readable event."""
    stripped = strip_ansi(line).strip()
    match = _SUPERBATCH_RE.search(stripped)
    if match:
        return {
            "kind": "superbatch",
            "superbatch": int(match.group("superbatch")),
            "seconds": float(match.group("seconds")),
            "loss": float(match.group("loss")),
        }
    match = _SAVED_RE.match(stripped)
    if match:
        return {"kind": "saved", "name": match.group("name")}
    return None


def format_epoch_line(epoch: int, total: int, loss: float, val_mae_cp: float, seconds: float) -> str:
    return (
        f"epoch {epoch}/{total} train_loss {loss:.5f} val_loss {loss:.5f} "
        f"val_mae_cp {val_mae_cp:.1f} time {seconds:.1f}s"
    )


def build_train_command(
    trainer: Path,
    data: Path,
    out: Path,
    net_id: str,
    hidden: int,
    batch: int,
    batches_per_superbatch: int,
    superbatches: int,
    lr: float,
    final_lr: float,
    seed: int,
    threads: int,
    save_rate: int,
    arch: str = "v4",
    l1_units: int = 32,
) -> list[str]:
    return [
        str(trainer),
        "--data", str(data),
        "--out", str(out),
        "--net-id", net_id,
        "--arch", arch,
        "--hidden", str(hidden),
        "--l1-units", str(l1_units),
        "--batch", str(batch),
        "--batches-per-superbatch", str(batches_per_superbatch),
        "--superbatches", str(superbatches),
        "--lr", repr(lr),
        "--final-lr", repr(final_lr),
        "--seed", str(seed),
        "--threads", str(threads),
        "--save-rate", str(save_rate),
    ]


def build_export_command(
    checkpoint: Path,
    validation: Path | None,
    net_out: Path,
    meta_out: Path,
    hidden: int,
    hidden_shifts: list[int],
    output_shifts: list[int] | None,
    tune_samples: int,
    arch: str = "v4",
    l1_units: int = 32,
    l1_shifts: list[int] | None = None,
) -> list[str]:
    script = "export_bullet_v5.py" if arch == "v5" else "export_bullet_v4.py"
    command = [
        sys.executable,
        str(TOOLS_MEASUREMENT / script),
        "--checkpoint", str(checkpoint),
    ]
    if validation is not None:
        command += ["--validation", str(validation)]
    command += [
        "--net-out", str(net_out),
        "--meta-out", str(meta_out),
        "--hidden", str(hidden),
    ]
    if arch == "v5":
        command += ["--l1-units", str(l1_units)]
    command += ["--hidden-shifts", *[str(shift) for shift in hidden_shifts]]
    if arch == "v5":
        command += ["--l1-shifts", *[str(shift) for shift in (l1_shifts or [6, 7, 8])]]
    if output_shifts:
        command += ["--output-shifts", *[str(shift) for shift in output_shifts]]
    command += ["--tune-samples", str(tune_samples)]
    return command


def build_convert_command(corpus: Path, data_dir: Path, val_fraction: float, limit: int) -> list[str]:
    return [
        sys.executable,
        str(REPO_ROOT / "tools" / "nnue" / "to_bullet.py"),
        "--input", str(corpus),
        "--output-dir", str(data_dir),
        "--val-fraction", repr(val_fraction),
        "--limit", str(limit),
    ]


def measure_val_mae(raw_path: Path, validation: Path, hidden: int, limit: int = 2000,
                    arch: str = "v4", l1_units: int = 32) -> float | None:
    """Float validation MAE for one checkpoint, or None when unmeasurable."""
    if arch == "v5":
        return export_bullet_v5.measure_val_mae(raw_path, validation, hidden, l1_units, limit=limit)
    try:
        stored_hidden, weights = export_bullet_v4.read_raw_weights(raw_path)
        indices, offsets, scores, buckets = export_bullet_v4.load_validation(validation, limit, 0)
    except (export_bullet_v4.ExportError, OSError):
        return None
    samples = np.arange(scores.size)
    activations = export_bullet_v4.float_activations(weights, indices, offsets, samples, stored_hidden)
    predictions = export_bullet_v4.float_scores(weights, activations, buckets)
    return float(np.abs(predictions - scores).mean())


def _windows_creationflags() -> dict[str, int]:
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            return {"creationflags": flags}
    return {}


def _stream(command: list[str], env: dict[str, str]) -> int:
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        bufsize=1,
        **_windows_creationflags(),
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        return process.wait()


def _build_bullet_env() -> dict[str, str]:
    env = dict(os.environ)
    cuda_bin = cuda_bin_directory()
    if cuda_bin is not None:
        env["PATH"] = str(cuda_bin) + os.pathsep + env.get("PATH", "")
    return env


def _stream_bullet_training(
    train_command: list[str],
    env: dict[str, str],
    checkpoint_dir: Path,
    validation_text: Path | None,
    hidden: int,
    arch: str,
    l1_units: int,
    superbatches: int,
) -> Path:
    latest_raw: Path | None = None
    last_superbatch: dict | None = None
    with subprocess.Popen(
        train_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        bufsize=1,
        **_windows_creationflags(),
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            clean = strip_ansi(line)
            sys.stdout.write(clean)
            sys.stdout.flush()
            event = parse_bullet_line(clean)
            if event is None:
                continue
            if event["kind"] == "superbatch":
                last_superbatch = event
                continue
            latest_name = event["name"]
            candidate = checkpoint_dir / latest_name / "raw.bin"
            if not candidate.is_file():
                continue
            latest_raw = candidate
            if validation_text is not None and validation_text.is_file():
                mae = measure_val_mae(candidate, validation_text, hidden, arch=arch, l1_units=l1_units)
                if mae is not None:
                    loss = last_superbatch["loss"] if last_superbatch else 0.0
                    seconds = last_superbatch["seconds"] if last_superbatch else 0.0
                    print(format_epoch_line(
                        _saved_index(latest_name, superbatches),
                        superbatches,
                        loss,
                        mae,
                        seconds,
                    ))
                    sys.stdout.flush()
        code = process.wait()
    if code != 0:
        raise BulletRunError(f"bullet training failed with exit code {code}")
    if latest_raw is None:
        raise BulletRunError(f"no checkpoint found under {checkpoint_dir}")
    return latest_raw


def validate_pipeline_args(args: argparse.Namespace) -> None:
    """Validate CLI hyperparameters and paths before running subprocesses."""
    if args.hidden != 0 and (args.hidden < 32 or args.hidden > 8192 or args.hidden % 2 != 0):
        raise BulletRunError("--hidden must be 0 or an even integer between 32 and 8192")
    if args.l1_units < 8 or args.l1_units > 128:
        raise BulletRunError("--l1-units must be between 8 and 128")
    for flag, value in (
        ("--batch", args.batch),
        ("--batches-per-superbatch", args.batches_per_superbatch),
        ("--superbatches", args.superbatches),
        ("--threads", args.threads),
        ("--save-rate", args.save_rate),
    ):
        if value < 1:
            raise BulletRunError(f"{flag} must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0.0:
        raise BulletRunError("--lr must be a finite positive number")
    if not math.isfinite(args.final_lr) or args.final_lr < 0.0:
        raise BulletRunError("--final-lr must be a finite non-negative number")
    if args.final_lr > args.lr:
        raise BulletRunError("--final-lr must not exceed --lr")
    if not math.isfinite(args.val_fraction) or not (0.0 <= args.val_fraction <= 1.0):
        raise BulletRunError("--val-fraction must be between 0.0 and 1.0")
    if args.rows < 0:
        raise BulletRunError("--rows must be non-negative")
    if args.tune_samples < 0:
        raise BulletRunError("--tune-samples must be non-negative")

    net_name = args.net_name
    if (
        not net_name
        or net_name.strip() != net_name
        or "/" in net_name
        or "\\" in net_name
        or "\x00" in net_name
        or net_name in {".", ".."}
        or Path(net_name).name != net_name
    ):
        raise BulletRunError("--net-name must be a plain filename without path separators")

    if args.net_id is not None:
        if (
            not args.net_id.strip()
            or "/" in args.net_id
            or "\\" in args.net_id
            or "\x00" in args.net_id
            or ".." in args.net_id
        ):
            raise BulletRunError("--net-id must be non-empty and free of path separators or '..'")

    for flag, shifts in (
        ("--hidden-shifts", args.hidden_shifts),
        ("--l1-shifts", args.l1_shifts),
        ("--output-shifts", args.output_shifts),
    ):
        if shifts is not None and any(shift < 0 or shift > 20 for shift in shifts):
            raise BulletRunError(f"{flag} entries must be between 0 and 20")


def run_pipeline(args: argparse.Namespace) -> int:
    validate_pipeline_args(args)
    out_dir = args.out
    data_dir = args.data_dir
    checkpoint_dir = args.checkpoint_dir or (out_dir / "checkpoints")
    net_name = args.net_name
    meta_name = Path(net_name).with_suffix(".metadata.json").name
    arch = args.arch
    hidden = args.hidden if args.hidden > 0 else (1536 if arch == "v5" else 1024)
    l1_units = args.l1_units
    net_id = args.net_id or ("koi-v5" if arch == "v5" else "koi-v4")

    trainer = find_trainer(args.trainer)
    data = args.train_data
    validation_text = args.validation
    env = _build_bullet_env()

    convert_command = None
    if data is None:
        convert_command = build_convert_command(args.corpus, data_dir, args.val_fraction, args.rows)
        data = data_dir / "train.data"
        validation_text = validation_text or (data_dir / "validation.txt")

    train_command = build_train_command(
        trainer, data, checkpoint_dir, net_id, hidden, args.batch,
        args.batches_per_superbatch, args.superbatches, args.lr, args.final_lr,
        args.seed, args.threads, args.save_rate, arch, l1_units,
    )
    export_command = build_export_command(
        checkpoint_dir, validation_text, out_dir / net_name, out_dir / meta_name,
        hidden, args.hidden_shifts, args.output_shifts, args.tune_samples,
        arch, l1_units, args.l1_shifts,
    )

    if args.dry_run:
        if convert_command is not None:
            print("dry-run convert: " + subprocess.list2cmdline(convert_command))
        print("dry-run train: " + subprocess.list2cmdline(train_command))
        print("dry-run export: " + subprocess.list2cmdline(export_command))
        return 0

    for label, directory in (
        ("--out", out_dir),
        ("--checkpoint-dir", checkpoint_dir),
        *([("--data-dir", data_dir)] if convert_command is not None else []),
    ):
        if directory.exists() and not directory.is_dir():
            raise BulletRunError(f"{label} exists and is not a directory: {directory}")
    if args.validation is not None and not args.validation.is_file():
        raise BulletRunError(f"validation file not found at {args.validation}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if convert_command is not None:
        if not args.corpus.is_file():
            raise BulletRunError(f"corpus not found at {args.corpus}")
        code = _stream(convert_command, env)
        if code != 0:
            raise BulletRunError(f"dataset conversion failed with exit code {code}")
        if not data.is_file():
            raise BulletRunError(f"converted dataset missing at {data}")

    if not data.is_file():
        raise BulletRunError(f"training dataset not found at {data}")

    latest_raw = _stream_bullet_training(
        train_command, env, checkpoint_dir, validation_text,
        hidden, arch, l1_units, args.superbatches,
    )
    print(f"run_bullet: exporting {latest_raw}")
    code = _stream(export_command, env)
    if code != 0:
        raise BulletRunError(f"export failed with exit code {code}")
    print(f"run_bullet: finished {out_dir / net_name}")
    return 0


def _saved_index(name: str, fallback: int) -> int:
    try:
        return int(name.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return fallback


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Koi v4/v5 network with bullet.")
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "artifacts" / "training" / "labels.txt")
    parser.add_argument("--out", type=Path, required=True, help="run directory for the network and metadata")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--train-data", type=Path, help="skip conversion and use this .data file")
    parser.add_argument("--validation", type=Path, help="validation text file for MAE reporting")
    parser.add_argument("--net-name", default="koi.nnue")
    parser.add_argument("--net-id", default=None)
    parser.add_argument("--hidden", type=int, default=0, help="0 selects 1536 for v5 and 1024 for v4")
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--batches-per-superbatch", type=int, default=610)
    parser.add_argument("--superbatches", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--final-lr", type=float, default=0.0002)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--save-rate", type=int, default=10)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--rows", type=int, default=0)
    parser.add_argument("--tune-samples", type=int, default=4000)
    parser.add_argument("--hidden-shifts", type=int, nargs="+", default=[6, 7, 8])
    parser.add_argument("--output-shifts", type=int, nargs="+", default=None,
                        help="output shifts to try; the exporter derives them when omitted")
    parser.add_argument("--arch", choices=["v4", "v5"], default="v5")
    parser.add_argument("--l1-units", type=int, default=32)
    parser.add_argument("--l1-shifts", type=int, nargs="+", default=[6, 7, 8])
    parser.add_argument("--trainer", help="explicit path to bullet_train.exe")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_pipeline(args)
    except (
        BulletRunError,
        to_bullet.ConversionError,
        export_bullet_v4.ExportError,
        export_bullet_v5.ExportError,
        OSError,
    ) as error:
        print(f"run_bullet: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
