#!/usr/bin/env python3
"""Export a deterministic opt-in Koi NNUE network (classical tuning removed 2026-10-28)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import struct
import sys
import tempfile
from collections.abc import Iterable
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - pure-Python fallback
    np = None


MEASUREMENT_DIR = pathlib.Path(__file__).resolve().parent
if str(MEASUREMENT_DIR) not in sys.path:
    sys.path.insert(0, str(MEASUREMENT_DIR))

RESULTS = {"1-0": "1-0", "0-1": "0-1", "1/2-1/2": "1/2-1/2", "1": "1-0", "-1": "0-1", "0": "1/2-1/2", "win": "1-0", "loss": "0-1", "draw": "1/2-1/2"}
NNUE_MAGIC = b"KOI-NNUE"
NNUE_FORMAT_VERSION = 2
NNUE_QUANTIZATION = b"int16/int8"
NNUE_FEATURE_SET = b"piece-square-king-pawn-v2"
NNUE_ARCHITECTURE = (960, 256, 32, 1)
NNUE_HYPERPARAMETERS = {
    "epochs": 1,
    "batch_size": 64,
    "learning_rate": 0.01,
    "quantization_scale": 32,
}


def valid_fen(fen: str) -> bool:
    import koi_chess as chess

    try:
        return chess.Board(fen).is_valid()
    except ValueError:
        return False


def parse_rows(text: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "," in line or "\t" in line:
            dialect = csv.excel_tab if "\t" in line and "," not in line else csv.excel
            parsed = next(csv.reader([line], dialect=dialect))
            if len(parsed) != 2:
                raise ValueError("each corpus row must contain FEN and result")
            fen, result = (value.strip() for value in parsed)
        elif "|" in line:
            fen, result = (value.strip() for value in line.split("|", 1))
        else:
            try:
                fen, result = line.rsplit(None, 1)
            except ValueError as error:
                raise ValueError("each corpus row must contain FEN and result") from error
        if fen.lower() == "fen" and result.lower() == "result":
            continue
        normalized_result = RESULTS.get(result.lower())
        if not normalized_result:
            raise ValueError(f"invalid result: {result}")
        fen = " ".join(fen.split())
        if not valid_fen(fen):
            raise ValueError(f"invalid FEN: {fen}")
        rows.append((fen, normalized_result))
    if not rows:
        raise ValueError("corpus must contain at least one data row")
    return rows


def canonical_corpus_text(rows: Iterable[tuple[str, str]]) -> str:
    return "\n".join(f"{fen},{result}" for fen, result in rows) + "\n"


def corpus_sha256(rows: Iterable[tuple[str, str]]) -> str:
    return hashlib.sha256(canonical_corpus_text(rows).encode("utf-8")).hexdigest()


def _pack_int16(values: Iterable[int]) -> bytes:
    if np is not None:
        arr = values if isinstance(values, np.ndarray) else np.asarray(list(values), dtype=np.int64)
        return arr.astype("<i2", copy=False).tobytes()
    return b"".join(struct.pack("<h", value) for value in values)


def _pack_int32(values: Iterable[int]) -> bytes:
    if np is not None:
        arr = values if isinstance(values, np.ndarray) else np.asarray(list(values), dtype=np.int64)
        return arr.astype("<i4", copy=False).tobytes()
    return b"".join(struct.pack("<i", value) for value in values)


def _pack_int8(values: Iterable[int]) -> bytes:
    if np is not None:
        arr = values if isinstance(values, np.ndarray) else np.asarray(list(values), dtype=np.int64)
        return arr.astype("<i1", copy=False).tobytes()
    return b"".join(struct.pack("<b", value) for value in values)


def nnue_payload(
    feature_weights: Iterable[int],
    hidden_bias: Iterable[int],
    bottleneck_weights: Iterable[int],
    bottleneck_bias: Iterable[int],
    output_weights: Iterable[int],
    output_bias: int,
) -> bytes:
    return b"".join(
        (
            _pack_int16(feature_weights),
            _pack_int32(hidden_bias),
            _pack_int8(bottleneck_weights),
            _pack_int32(bottleneck_bias),
            _pack_int8(output_weights),
            struct.pack("<i", output_bias),
        )
    )


def nnue_container(payload: bytes) -> tuple[bytes, str]:
    payload_hash = hashlib.sha256(payload).hexdigest()
    header = struct.pack(
        "<8sI4IHHQ",
        NNUE_MAGIC,
        NNUE_FORMAT_VERSION,
        *NNUE_ARCHITECTURE,
        len(NNUE_QUANTIZATION),
        len(NNUE_FEATURE_SET),
        len(payload),
    )
    encoded = (
        header
        + bytes.fromhex(payload_hash)
        + NNUE_QUANTIZATION
        + NNUE_FEATURE_SET
        + payload
    )
    return encoded, payload_hash


def nnue_container_v3(
    payload: bytes, hidden_shift: int, bottleneck_shift: int, output_shift: int
) -> tuple[bytes, str]:
    """Version-3 container: the v2 layout plus the three fixed-point shifts."""
    payload_hash = hashlib.sha256(payload).hexdigest()
    header = struct.pack(
        "<8sI4I4B",
        NNUE_MAGIC,
        3,
        *NNUE_ARCHITECTURE,
        hidden_shift,
        bottleneck_shift,
        output_shift,
        0,
    )
    header += struct.pack(
        "<HHQ", len(NNUE_QUANTIZATION), len(NNUE_FEATURE_SET), len(payload)
    )
    encoded = (
        header
        + bytes.fromhex(payload_hash)
        + NNUE_QUANTIZATION
        + NNUE_FEATURE_SET
        + payload
    )
    return encoded, payload_hash


def synthetic_nnue_payload(seed: int) -> bytes:
    input_units, hidden_units, bottleneck_units, _ = NNUE_ARCHITECTURE
    feature_weights = [
        ((index * 31 + seed * 7) % 7) - 3
        for index in range(input_units * hidden_units)
    ]
    hidden_bias = [((index * 13 + seed * 5) % 9) - 4 for index in range(hidden_units)]
    bottleneck_weights = [
        ((index * 17 + seed * 3) % 5) - 2
        for index in range(hidden_units * bottleneck_units)
    ]
    bottleneck_bias = [
        ((index * 19 + seed * 11) % 9) - 4 for index in range(bottleneck_units)
    ]
    output_weights = [((index * 23 + seed) % 5) - 2 for index in range(bottleneck_units)]
    output_bias = (seed % 9) - 4
    return nnue_payload(
        feature_weights,
        hidden_bias,
        bottleneck_weights,
        bottleneck_bias,
        output_weights,
        output_bias,
    )


def _parse_board_for_nnue(fen: str) -> list[str | None]:
    board: list[str | None] = [None] * 64
    ranks = fen.split()[0].split("/")
    for row, encoded_rank in enumerate(ranks):
        file_index = 0
        for character in encoded_rank:
            if character.isdigit():
                file_index += int(character)
                continue
            board[(7 - row) * 8 + file_index] = character
            file_index += 1
    return board


def nnue_v2_features(fen: str) -> list[int]:
    board = _parse_board_for_nnue(fen)
    encoded = [0] * NNUE_ARCHITECTURE[0]
    counts = [[0] * 8 for _ in range(2)]
    pawns: list[list[int]] = [[], []]
    piece_offsets = {"p": 0, "n": 1, "b": 2, "r": 3, "q": 4}
    kings: list[int | None] = [None, None]

    for square, piece in enumerate(board):
        if piece is None:
            continue
        color = 0 if piece.isupper() else 1
        piece_type = piece.lower()
        if piece_type == "k":
            kings[color] = square
            continue
        if piece_type in piece_offsets:
            encoded[(color * 6 + piece_offsets[piece_type]) * 64 + square] = 1
        if piece_type == "p":
            file_index = square % 8
            counts[color][file_index] += 1
            pawns[color].append(square)

    for color, king_square in enumerate(kings):
        if king_square is not None:
            encoded[768 + color * 64 + king_square] = 1

    for color in range(2):
        enemy = 1 - color
        for file_index in range(8):
            file_pawns = [square for square in pawns[color] if square % 8 == file_index]
            if not file_pawns:
                continue
            adjacent = any(
                counts[color][adjacent_file] > 0
                for adjacent_file in (file_index - 1, file_index + 1)
                if 0 <= adjacent_file < 8
            )
            isolated = False
            passed = False
            for square in file_pawns:
                rank = square // 8
                if not adjacent:
                    isolated = True
                enemy_ahead = any(
                    abs(enemy_square % 8 - file_index) <= 1
                    and (enemy_square // 8 > rank if color == 0 else enemy_square // 8 < rank)
                    for enemy_square in pawns[enemy]
                )
                if not enemy_ahead:
                    passed = True
            base = 896 + color * 32 + file_index * 4
            encoded[base] = 1
            encoded[base + 1] = int(counts[color][file_index] >= 2)
            encoded[base + 2] = int(isolated)
            encoded[base + 3] = int(passed)
    return encoded


def _clamp_round(value: float, lower: int, upper: int) -> int:
    return max(lower, min(upper, int(round(value))))


def _compute_legacy_bottleneck_activations(
    sample_features: list[list[int]],
    feature_weights: list[int],
    hidden_bias: list[int],
    bottleneck_weights: list[int],
    bottleneck_bias: list[int],
    bottleneck_shift: int,
) -> list[list[int]]:
    if np is not None and sample_features:
        x = np.asarray(sample_features, dtype=np.int64)
        w0 = np.asarray(feature_weights, dtype=np.int64).reshape(960, 256)
        b0 = np.asarray(hidden_bias, dtype=np.int64)
        w1 = np.asarray(bottleneck_weights, dtype=np.int64).reshape(256, 32)
        b1 = np.asarray(bottleneck_bias, dtype=np.int64)
        hidden = np.clip(x @ w0 + b0, 0, 127)
        bottleneck = np.clip(((hidden @ w1) >> bottleneck_shift) + b1, 0, 127)
        return bottleneck.tolist()
    activations: list[list[int]] = []
    for active in sample_features:
        hidden_sums = list(hidden_bias)
        for feature, is_active in enumerate(active):
            if not is_active:
                continue
            base = feature * 256
            for hidden in range(256):
                hidden_sums[hidden] += feature_weights[base + hidden]
        hidden_values = [min(127, max(0, value)) for value in hidden_sums]
        bottleneck_sums = [0] * 32
        for hidden, value in enumerate(hidden_values):
            if value == 0:
                continue
            base = hidden * 32
            for bottleneck in range(32):
                bottleneck_sums[bottleneck] += value * bottleneck_weights[base + bottleneck]
        activations.append(
            [
                min(127, max(0, (value >> bottleneck_shift) + bias))
                for value, bias in zip(bottleneck_sums, bottleneck_bias)
            ]
        )
    return activations


def _select_legacy_output_shift(
    output: list[float],
    output_bias: float,
    activations: list[list[int]],
    reference: list[float],
    hidden_scale: float,
    score_scale: float,
) -> tuple[float, int, list[int], int]:
    best: tuple[float, int, list[int], int] | None = None
    act_arr = np.asarray(activations, dtype=np.int64) if (np is not None and activations) else None
    ref_arr = np.asarray(reference, dtype=np.float64) if (np is not None and activations) else None
    out_arr = np.asarray(output, dtype=np.float64) if np is not None else None
    for output_shift in (3, 4, 5, 6, 7):
        final_scale = score_scale * float(2 ** output_shift) / hidden_scale
        if np is not None and act_arr is not None and ref_arr is not None and out_arr is not None:
            cand_w_arr = np.clip(np.rint(out_arr * final_scale), -128, 127).astype(np.int64)
            candidate_bias = _clamp_round(
                output_bias * score_scale * float(2 ** output_shift),
                -2147483648,
                2147483647,
            )
            scores = (act_arr @ cand_w_arr + candidate_bias) >> output_shift
            mae = float(np.mean(np.abs(scores.astype(np.float64) - ref_arr)))
            candidate_weights = cand_w_arr.tolist()
        else:
            candidate_weights = [_clamp_round(value * final_scale, -128, 127) for value in output]
            candidate_bias = _clamp_round(
                output_bias * score_scale * float(2 ** output_shift),
                -2147483648,
                2147483647,
            )
            error = 0.0
            for values, target in zip(activations, reference):
                score = candidate_bias
                for value, weight in zip(values, candidate_weights):
                    score += value * weight
                error += abs((score >> output_shift) - target)
            mae = error / max(1, len(activations))
        if best is None or mae < best[0]:
            best = (mae, output_shift, candidate_weights, candidate_bias)
    assert best is not None
    return best


def _mps_available(torch_mod: Any) -> bool:
    return bool(
        hasattr(torch_mod, "backends")
        and hasattr(torch_mod.backends, "mps")
        and torch_mod.backends.mps.is_available()
    )


def _train_legacy_torch_model(
    rows: list[tuple[str, str]], seed: int, device_name: str
) -> tuple[object, object, object]:
    try:
        import torch  # type: ignore
    except ImportError as error:
        raise ValueError("PyTorch is required for --backend torch; use --backend synthetic") from error

    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested but PyTorch reports no CUDA device")
    if device_name == "mps" and not _mps_available(torch):
        raise ValueError("--device mps requested but PyTorch reports no MPS device")
    if device_name == "cuda":
        device = torch.device("cuda")
    elif device_name == "mps":
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)
    if device.type != "mps":
        torch.use_deterministic_algorithms(True)
    model = torch.nn.Sequential(
        torch.nn.Linear(960, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 1),
    ).to(device)
    inputs = torch.tensor(
        [nnue_v2_features(fen) for fen, _ in rows],
        dtype=torch.float32,
        device=device,
    )
    label_values = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}
    labels = torch.tensor(
        [[label_values[result]] for _, result in rows],
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=NNUE_HYPERPARAMETERS["learning_rate"])
    loss_function = torch.nn.MSELoss()
    for _ in range(NNUE_HYPERPARAMETERS["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(inputs), labels)
        loss.backward()
        optimizer.step()
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    return torch, model, inputs


def _quantize_legacy_hidden_and_bottleneck(
    state: dict[str, object],
    hidden_scale: float,
    bottleneck_scale: float,
) -> tuple[list[int], list[int], list[int], list[int], list[float], float]:
    if np is not None:
        first_np = state["0.weight"].detach().cpu().numpy().astype(np.float64)
        first_bias_np = state["0.bias"].detach().cpu().numpy().astype(np.float64)
        second_np = state["2.weight"].detach().cpu().numpy().astype(np.float64)
        second_bias_np = state["2.bias"].detach().cpu().numpy().astype(np.float64)
        output = state["4.weight"].detach().cpu().tolist()[0]
        output_bias = float(state["4.bias"].detach().cpu().tolist()[0])
        feature_weights = (
            np.clip(np.rint(first_np.T * hidden_scale), -32768, 32767)
            .astype(np.int64)
            .reshape(-1)
            .tolist()
        )
        hidden_bias = (
            np.clip(np.rint(first_bias_np * hidden_scale), -2147483648, 2147483647)
            .astype(np.int64)
            .tolist()
        )
        bottleneck_weights = (
            np.clip(np.rint(second_np.T * bottleneck_scale), -128, 127)
            .astype(np.int64)
            .reshape(-1)
            .tolist()
        )
        bottleneck_bias = (
            np.clip(np.rint(second_bias_np * hidden_scale), -2147483648, 2147483647)
            .astype(np.int64)
            .tolist()
        )
        return feature_weights, hidden_bias, bottleneck_weights, bottleneck_bias, output, output_bias
    first = state["0.weight"].detach().cpu().tolist()
    first_bias = state["0.bias"].detach().cpu().tolist()
    second = state["2.weight"].detach().cpu().tolist()
    second_bias = state["2.bias"].detach().cpu().tolist()
    output = state["4.weight"].detach().cpu().tolist()[0]
    output_bias = state["4.bias"].detach().cpu().tolist()[0]

    feature_weights = [
        _clamp_round(first[hidden][feature] * hidden_scale, -32768, 32767)
        for feature in range(960)
        for hidden in range(256)
    ]
    hidden_bias = [
        _clamp_round(value * hidden_scale, -2147483648, 2147483647) for value in first_bias
    ]
    bottleneck_weights = [
        _clamp_round(second[bottleneck][hidden] * bottleneck_scale, -128, 127)
        for hidden in range(256)
        for bottleneck in range(32)
    ]
    bottleneck_bias = [
        _clamp_round(value * hidden_scale, -2147483648, 2147483647) for value in second_bias
    ]
    return feature_weights, hidden_bias, bottleneck_weights, bottleneck_bias, output, output_bias


def torch_nnue_payload(
    rows: list[tuple[str, str]], seed: int, device_name: str
) -> tuple[bytes, str, dict[str, int | float]]:
    """Train the legacy torch model and export a version-3 container.

    The version-2 container has a single shared quantization scale, so a trained
    model's weights round to zero and the integer forward pass degenerates.
    Version 3 stores explicit per-layer shifts instead: s1/s2 are fixed and the
    output shift k3 is grid-searched so the integer forward pass reproduces the
    float model on a sample of the training rows.
    """
    torch, model, inputs = _train_legacy_torch_model(rows, seed, device_name)

    # A result unit of +-1 maps to +-score_scale centipawns; the shifts give the
    # int8 bottleneck/output layers enough resolution to carry that scale.
    hidden_shift = 7
    bottleneck_shift = 7
    score_scale = 400.0
    hidden_scale = float(2 ** hidden_shift)
    bottleneck_scale = float(2 ** bottleneck_shift)

    (
        feature_weights,
        hidden_bias,
        bottleneck_weights,
        bottleneck_bias,
        output,
        output_bias,
    ) = _quantize_legacy_hidden_and_bottleneck(
        model.state_dict(), hidden_scale, bottleneck_scale
    )

    # Hidden and bottleneck activations do not depend on the output shift, so
    # compute them once and grid-search only the final layer.
    sample_size = min(len(rows), 32)
    sample_features = [nnue_v2_features(fen) for fen, _ in rows[:sample_size]]
    activations = _compute_legacy_bottleneck_activations(
        sample_features,
        feature_weights,
        hidden_bias,
        bottleneck_weights,
        bottleneck_bias,
        bottleneck_shift,
    )

    model.eval()
    with torch.no_grad():
        reference = [
            row[0] * score_scale
            for row in model(inputs[:sample_size]).detach().cpu().tolist()
        ]

    mae, output_shift, output_weights, output_bias_q = _select_legacy_output_shift(
        output, output_bias, activations, reference, hidden_scale, score_scale
    )

    payload = nnue_payload(
        feature_weights,
        hidden_bias,
        bottleneck_weights,
        bottleneck_bias,
        output_weights,
        output_bias_q,
    )
    network, payload_hash = nnue_container_v3(
        payload, hidden_shift, bottleneck_shift, output_shift
    )
    fixed_point: dict[str, int | float] = {
        "hidden_shift": hidden_shift,
        "bottleneck_shift": bottleneck_shift,
        "output_shift": output_shift,
        "score_scale": score_scale,
        "quantization_mae_cp": round(mae, 3),
    }
    return network, payload_hash, fixed_point


def _nnue_split_paths(args: argparse.Namespace) -> dict[str, pathlib.Path]:
    explicit = {name: getattr(args, name) for name in ("train", "validation", "holdout")}
    if args.manifest is not None:
        if any(path is not None for path in explicit.values()):
            raise ValueError("--manifest cannot be combined with --train/--validation/--holdout")
        manifest_path = args.manifest
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        values = manifest.get("splits", manifest)
        try:
            explicit = {
                name: pathlib.Path(values[name])
                for name in ("train", "validation", "holdout")
            }
        except (KeyError, TypeError) as error:
            raise ValueError("NNUE manifest must contain train, validation, and holdout paths") from error
        explicit = {
            name: path if path.is_absolute() else manifest_path.parent / path
            for name, path in explicit.items()
        }
    elif not all(path is not None for path in explicit.values()):
        raise ValueError("NNUE export requires --manifest or all three split corpus paths")
    return {name: path for name, path in explicit.items() if path is not None}


def _same_path(left: pathlib.Path, right: pathlib.Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return os.path.normcase(os.path.abspath(str(left))) == os.path.normcase(
            os.path.abspath(str(right))
        )


def _atomic_write_bytes(path: pathlib.Path, payload: bytes) -> None:
    if path.is_dir():
        raise ValueError(f"output path points to an existing directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_text(path: pathlib.Path, content: str) -> None:
    _atomic_write_bytes(path, content.encode("utf-8"))


def nnue_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Export a deterministic Koi NNUE network")
    parser.add_argument("--manifest", type=pathlib.Path)
    parser.add_argument("--train", type=pathlib.Path)
    parser.add_argument("--validation", type=pathlib.Path)
    parser.add_argument("--holdout", type=pathlib.Path)
    parser.add_argument("--output-network", type=pathlib.Path, required=True)
    parser.add_argument("--output-metadata", type=pathlib.Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=("synthetic", "torch", "auto"), default="synthetic")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    args = parser.parse_args(argv)
    try:
        output_network = args.output_network
        metadata_path = args.output_metadata or output_network.with_suffix(
            output_network.suffix + ".json"
        )
        if output_network.is_dir():
            raise ValueError(f"--output-network points to an existing directory: {output_network}")
        if metadata_path.is_dir():
            raise ValueError(f"--output-metadata points to an existing directory: {metadata_path}")
        if _same_path(output_network, metadata_path):
            raise ValueError("--output-network and --output-metadata must target distinct files")
        split_paths = _nnue_split_paths(args)
        input_paths: list[tuple[str, pathlib.Path]] = list(split_paths.items())
        if args.manifest is not None:
            input_paths.append(("manifest", args.manifest))
        for input_name, input_path in input_paths:
            if _same_path(output_network, input_path):
                raise ValueError(f"--output-network must not overwrite {input_name} input: {input_path}")
            if _same_path(metadata_path, input_path):
                raise ValueError(f"--output-metadata must not overwrite {input_name} input: {input_path}")
        splits = {
            name: parse_rows(path.read_text(encoding="utf-8-sig"))
            for name, path in split_paths.items()
        }
        backend = args.backend
        device = args.device
        optional_dependencies: dict[str, str] = {}
        fixed_point: dict[str, int | float] = {}
        format_version = NNUE_FORMAT_VERSION
        if backend == "auto":
            backend = "synthetic"
        if backend == "torch":
            try:
                import torch  # type: ignore
            except ImportError as error:
                raise ValueError(
                    "PyTorch is required for --backend torch; use --backend synthetic"
                ) from error
            optional_dependencies["torch"] = torch.__version__
            if device == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                elif _mps_available(torch):
                    device = "mps"
                else:
                    device = "cpu"
            network, payload_hash, fixed_point = torch_nnue_payload(
                splits["train"], args.seed, device
            )
            format_version = 3
        else:
            if device == "auto":
                device = "cpu"
            payload = synthetic_nnue_payload(args.seed)
            network, payload_hash = nnue_container(payload)
        metadata: dict[str, Any] = {
            "schema": "koi-nnue-training-metadata-v1",
            "format_version": format_version,
            "feature_set": NNUE_FEATURE_SET.decode("ascii"),
            "architecture": list(NNUE_ARCHITECTURE),
            "quantization": NNUE_QUANTIZATION.decode("ascii"),
            "activation": "clipped-relu",
            "seed": args.seed,
            "backend": backend,
            "device": device,
            "hyperparameters": dict(NNUE_HYPERPARAMETERS),
            "split_hashes": {name: corpus_sha256(rows) for name, rows in splits.items()},
            "split_counts": {name: len(rows) for name, rows in splits.items()},
            "corpus_sha256": corpus_sha256(splits["train"]),
            "payload_sha256": payload_hash,
            "network_sha256": hashlib.sha256(network).hexdigest(),
            "command": [sys.executable, str(pathlib.Path(__file__).resolve()), *argv],
            "optional_dependencies": optional_dependencies,
        }
        if fixed_point:
            metadata["fixed_point"] = fixed_point
        _atomic_write_bytes(output_network, network)
        _atomic_write_text(
            metadata_path,
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        )
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as error:
        print(f"tune_eval.py nnue: {error}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str]) -> int:
    if argv and argv[0] == "nnue":
        return nnue_main(argv[1:])
    print(
        "tune_eval.py: legacy classical parameter tuning was retired (2026-10-28); "
        "only the 'nnue' subcommand remains.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
