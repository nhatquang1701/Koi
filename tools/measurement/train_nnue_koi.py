#!/usr/bin/env python3
"""Train a KOI-NNUE network (v4 ``halfka-king-bucket-v1``, v5 dual-perspective
``halfka-king-bucket-v1+threat-pairs-v1``, or v6 with the antisymmetric diff
channel).

Reads either a ``koi-dataset-v1``/``koi-dataset-v2`` binary dataset (sparse
indices, produced by ``koi_dataset.py``) or the ``FEN;cp;best_move`` text
corpus, trains a feature-transformer network on CPU with PyTorch, then
quantizes it so that the integer forward pass reproduces the C++ ``NnueWorker``
semantics:

v4 (``--arch v4``):

    hidden[h] = clamp(clip(hidden_bias[h] + sum_f x[f] * feature_weights[f, h],
                           -2^31, 2^31 - 1), 0, 127)
    pairs[j]  = hidden[j] * hidden[j + hidden/2]
    score     = (output_bias[b] + sum_j output_weights[b, j] * pairs[j]) >> k3

v5 (``--arch v5``, the default):

    own/opp[h] = clamp(clip(hidden_bias[h] + sum_f x[h] * feature_weights[f, h],
                            -2^31, 2^31 - 1), 0, 127)
    pairs[j]   = own[j] * opp[j]                       # j < hidden
    l1[k]      = clamp((sum_j l1_weights[k, j] * pairs[j] + l1_bias[k]) >> s_l1,
                       0, 127)
    score      = (output_bias[b] + sum_k output_weights[b, k] * l1[k]) >> k3

v6 (``--arch v6``):

    own/opp[h] = clamp(clip(hidden_bias[h] + sum_f x[h] * feature_weights[f, h],
                            -2^31, 2^31 - 1), 0, 127)
    pairs[j]   = own[j] * opp[j]
    diff[j]    = own[j] - opp[j]                       # antisymmetric channel
    l1[k]      = clamp((sum_j l1_weights[k, j] * pairs[j]) >> sp
                       + (sum_j l1_diff_weights[k, j] * diff[j]) >> sd
                       + l1_bias[k], 0, 127)
    score      = (output_bias[b] + sum_k output_weights[b, k] * l1[k]) >> k3

The ``diff`` channel makes the head antisymmetric under swapping the own and
opponent perspectives, which the v5 pair-only head cannot represent.  The pair
and diff channels quantize on independent integer scales and use separate
shifts ``sp = l1_shift`` and ``sd = l1_diff_shift``; each channel lands on the
``127 * l1_pre`` integer scale after its own arithmetic shift:

    pairs_f in [0, 1]   -> pairs_int = 127^2 * pairs_f
    diff_f  in [-1, 1]  -> diff_int  = 127 * diff_f
    l1_weights_q      = round(l1_weights_f * 2^sp / 127)
    l1_diff_weights_q = round(l1_diff_weights_f * 2^sd)
    l1_bias_q         = round(l1_bias_f * 127)

A shared shift quantizes the pair weights with a 127/2^sp step (30.26% of the
pair weights round to zero at sp = 8) while being 127x too coarse for the diff
weights, so the trainer searches ``sp`` and ``sd`` separately.

with ``b = min(7, (32 - pieces) / 4)``.  The exported v4 container is version 4
(``hidden_shift``/``output_shift`` bytes, metadata ``koi-nnue-training-metadata-v2``);
the v5 and v6 containers are version 5/6 (``hidden_shift``/``output_shift``/
``l1_shift`` bytes, metadata ``koi-nnue-training-metadata-v3``); the v6 payload
inserts the int8 diff weights directly after the int8 pair weights, and the v6
header writes ``l1_diff_shift`` into the byte v5 reserves (0 selects the legacy
combined ``(pairs + diff) >> l1_shift`` head, nonzero the split head).

The trainer prints structured epoch and quantization progress lines:

    epoch <i>/<n> train_loss <f> val_loss <f> val_mae_cp <f> time <f>s
    quantization <arch> ... val_mae_cp <f> [saturation <f>]
    selected <arch> ... val_mae_cp <f>
    wrote <net> (<bytes> bytes) and <metadata>
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import hashlib
import inspect
import itertools
import json
import math
import os
import pathlib
import struct
import sys
import tempfile
import time

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - exercised only without PyTorch
    torch = None
    nn = None
    F = None

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

try:
    import koi_dataset
except ImportError:  # pragma: no cover - reported when the text path is used
    koi_dataset = None

MAGIC = b"KOI-NNUE"
VERSION = 4
V5_VERSION = 5
V6_VERSION = 6
V8_VERSION = 8
INPUT_UNITS = 12 * 12 * 64
V5_INPUT_UNITS = 36864
OUTPUT_BUCKETS = 8
QUANTIZATION = b"int16/int8"
FEATURE_SET = b"halfka-king-bucket-v1"
THREAT_FEATURE_SET = b"threat-pairs-v1"
V5_FEATURE_SET = b"halfka-king-bucket-v1+threat-pairs-v1"
V5_L1_UNITS = 32
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
W1_LIMIT = 32767
W2_LIMIT = 127
L1_LIMIT = 127
MAX_SHIFT = 20
TARGET_SCALE = 100.0


class TrainerError(Exception):
    """A user-facing trainer error."""


def _same_path(left: pathlib.Path | str, right: pathlib.Path | str) -> bool:
    left_path = pathlib.Path(left)
    right_path = pathlib.Path(right)
    try:
        return os.path.normcase(str(left_path.resolve(strict=False))) == os.path.normcase(
            str(right_path.resolve(strict=False))
        )
    except OSError:
        return os.path.normcase(os.path.abspath(left_path)) == os.path.normcase(
            os.path.abspath(right_path)
        )


def log(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def _require_dataset_module():
    if koi_dataset is None:
        raise TrainerError(
            "the text corpus path needs koi_dataset.py with the in-tree koi_chess "
            "package; pass --dataset to use a binary dataset"
        )
    return koi_dataset


_FEN_PIECE_MAP = {
    "P": (1, True), "N": (2, True), "B": (3, True), "R": (4, True), "Q": (5, True), "K": (6, True),
    "p": (1, False), "n": (2, False), "b": (3, False), "r": (4, False), "q": (5, False), "k": (6, False),
}
# Precomputed (white_plane_offset, black_plane_offset, is_white, is_king) per FEN piece char.
_FEN_PIECE_FAST = {
    ch: ((pt - 1) * 64 if is_white else (pt + 5) * 64,
         (pt - 1) * 64 if not is_white else (pt + 5) * 64,
         is_white,
         pt == 6)
    for ch, (pt, is_white) in _FEN_PIECE_MAP.items()
}
_STRUCT_H = struct.Struct("<H")
_STRUCT_4H = struct.Struct("<4H")
_STRUCT_I = struct.Struct("<i")


def _king_bucket_for_sq(king_sq: int | None, perspective_white: bool) -> int:
    if king_sq is None:
        return 0
    sq = king_sq if perspective_white else (king_sq ^ 56)
    file = sq & 7
    rank = sq >> 3
    mirrored_file = file + 4 if file < 4 else file
    zone = 0 if rank <= 2 else (1 if rank <= 5 else 2)
    return zone * 4 + (mirrored_file - 4)


_KING_BUCKET_WHITE_BASE = tuple(_king_bucket_for_sq(sq, True) * 768 for sq in range(64))
_KING_BUCKET_BLACK_BASE = tuple(_king_bucket_for_sq(sq, False) * 768 for sq in range(64))


def encode_fen_halfka_dual(fen: str) -> tuple[list[int], list[int], int] | None:
    """Fast pure-Python HalfKA encoder for ``halfka-king-bucket-v1`` (own & opp)."""
    fields = fen.split()
    if len(fields) < 2:
        return None
    board_str, turn_str = fields[0], fields[1]
    if turn_str == "w":
        stm_white = True
    elif turn_str == "b":
        stm_white = False
    else:
        return None
    ranks = board_str.split("/")
    if len(ranks) != 8:
        return None
    piece_fast = _FEN_PIECE_FAST
    w_entries: list[int] = []
    b_entries: list[int] = []
    w_king = -1
    b_king = -1
    for r_idx, rank_str in enumerate(ranks):
        rank_base = (7 - r_idx) * 8
        file = 0
        for ch in rank_str:
            info = piece_fast.get(ch)
            if info is not None:
                if file >= 8:
                    return None
                sq = rank_base + file
                w_off, b_off, is_white, is_king = info
                w_entries.append(w_off + sq)
                b_entries.append(b_off + (sq ^ 56))
                if is_king:
                    if is_white:
                        w_king = sq
                    else:
                        b_king = sq
                file += 1
            elif "1" <= ch <= "8":
                file += ord(ch) - 48
            else:
                return None
        if file != 8:
            return None
    if w_king < 0 or b_king < 0:
        return None
    w_base = _KING_BUCKET_WHITE_BASE[w_king]
    b_base = _KING_BUCKET_BLACK_BASE[b_king]
    w_idx = [w_base + v for v in w_entries]
    b_idx = [b_base + v for v in b_entries]
    w_idx.sort()
    b_idx.sort()
    n_pieces = len(w_entries)
    bucket = 0 if n_pieces > 32 else min(7, (32 - n_pieces) // 4)
    if stm_white:
        return w_idx, b_idx, bucket
    return b_idx, w_idx, bucket


def _encode_text_chunk_v4(payload: tuple[list[str], int]) -> tuple[list[list[int]], list[int]]:
    lines, max_abs_cp = payload
    chunks: list[list[int]] = []
    scores: list[int] = []
    for line in lines:
        parts = line.strip().split(";")
        if len(parts) < 2:
            continue
        try:
            cp = int(parts[1])
        except ValueError:
            continue
        if abs(cp) > max_abs_cp:
            continue
        encoded = encode_fen_halfka_dual(parts[0])
        if encoded is None:
            continue
        chunks.append(encoded[0])
        scores.append(cp)
    return chunks, scores


def _encode_text_chunk_v4_dual(
    payload: tuple[list[str], int]
) -> tuple[list[list[int]], list[list[int]], list[int], list[int]]:
    lines, max_abs_cp = payload
    own_rows: list[list[int]] = []
    opp_rows: list[list[int]] = []
    scores: list[int] = []
    buckets: list[int] = []
    for line in lines:
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        parts = raw.split(";")
        if len(parts) < 2:
            continue
        try:
            cp = int(parts[1])
        except ValueError:
            continue
        if abs(cp) > max_abs_cp:
            continue
        encoded = encode_fen_halfka_dual(parts[0])
        if encoded is None:
            continue
        own_idx, opp_idx, bucket = encoded
        own_rows.append(own_idx)
        opp_rows.append(opp_idx)
        scores.append(cp)
        buckets.append(bucket)
    return own_rows, opp_rows, scores, buckets


def load_text_corpus(
    path: pathlib.Path, limit: int, workers: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode a ``FEN;cp;best_move`` corpus into HalfKA sparse indices."""
    max_abs_cp = koi_dataset.MAX_ABS_CP if koi_dataset is not None else 4000
    if not path.is_file():
        raise TrainerError(f"corpus not found: {path}")
    chunks: list[list[int]] = []
    scores: list[int] = []
    try:
        handle_cm = path.open("r", encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise TrainerError(f"cannot open corpus {path}: {exc}") from exc
    with handle_cm as handle:
        if workers > 1 and not limit:
            all_lines = handle.readlines()
            if len(all_lines) >= 4096:
                chunk_size = max(1024, (len(all_lines) + workers * 4 - 1) // (workers * 4))
                work = [
                    (all_lines[i : i + chunk_size], max_abs_cp)
                    for i in range(0, len(all_lines), chunk_size)
                ]
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    for sub_chunks, sub_scores in pool.map(_encode_text_chunk_v4, work):
                        chunks.extend(sub_chunks)
                        scores.extend(sub_scores)
                return _pack_rows(chunks, scores)
            sub_chunks, sub_scores = _encode_text_chunk_v4((all_lines, max_abs_cp))
            return _pack_rows(sub_chunks, sub_scores)
        for line in handle:
            parts = line.strip().split(";")
            if len(parts) < 2:
                continue
            try:
                cp = int(parts[1])
            except ValueError:
                continue
            if abs(cp) > max_abs_cp:
                continue
            encoded = encode_fen_halfka_dual(parts[0])
            if encoded is None:
                continue
            own_idx, _, _ = encoded
            chunks.append(own_idx)
            scores.append(cp)
            if limit and len(scores) >= limit:
                break
    return _pack_rows(chunks, scores)


def load_text_corpus_v4_dual(
    path: pathlib.Path, limit: int, workers: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode one or more ``FEN;cp;best_move`` files into own/opp HalfKA indices."""
    max_abs_cp = koi_dataset.MAX_ABS_CP if koi_dataset is not None else 4000
    if not path.is_file():
        raise TrainerError(f"corpus not found: {path}")
    own_rows: list[list[int]] = []
    opp_rows: list[list[int]] = []
    scores: list[int] = []
    buckets: list[int] = []
    try:
        handle_cm = path.open("r", encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise TrainerError(f"cannot open corpus {path}: {exc}") from exc
    with handle_cm as handle:
        if workers > 1 and not limit:
            all_lines = handle.readlines()
            if len(all_lines) >= 4096:
                chunk_size = max(1024, (len(all_lines) + workers * 4 - 1) // (workers * 4))
                work = [
                    (all_lines[i : i + chunk_size], max_abs_cp)
                    for i in range(0, len(all_lines), chunk_size)
                ]
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    for sub_own, sub_opp, sub_scores, sub_buckets in pool.map(
                        _encode_text_chunk_v4_dual, work
                    ):
                        own_rows.extend(sub_own)
                        opp_rows.extend(sub_opp)
                        scores.extend(sub_scores)
                        buckets.extend(sub_buckets)
            else:
                own_rows, opp_rows, scores, buckets = _encode_text_chunk_v4_dual(
                    (all_lines, max_abs_cp)
                )
        else:
            for line in handle:
                raw = line.strip()
                if not raw or raw.startswith("#"):
                    continue
                parts = raw.split(";")
                if len(parts) < 2:
                    continue
                try:
                    cp = int(parts[1])
                except ValueError:
                    continue
                if abs(cp) > max_abs_cp:
                    continue
                encoded = encode_fen_halfka_dual(parts[0])
                if encoded is None:
                    continue
                own_idx, opp_idx, bucket = encoded
                own_rows.append(own_idx)
                opp_rows.append(opp_idx)
                scores.append(cp)
                buckets.append(bucket)
                if limit and len(scores) >= limit:
                    break
    if not scores:
        raise TrainerError(f"corpus {path} produced no usable rows")
    own_flat, own_offsets, _ = _pack_rows(own_rows, scores)
    opp_flat, opp_offsets, packed_scores = _pack_rows(opp_rows, scores)
    return (own_flat, own_offsets, opp_flat, opp_offsets, packed_scores,
            np.asarray(buckets, dtype=np.int64))


def load_binary_dataset_v4_dual(
    path: pathlib.Path, limit: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a ``koi-dataset-v2`` file, keeping only group A (HalfKA < 9216) indices."""
    if not path.is_file():
        raise TrainerError(f"dataset not found: {path}")
    cache_path = path.with_suffix(path.suffix + ".npz")
    if not limit and cache_path.is_file() and cache_path.stat().st_mtime >= path.stat().st_mtime:
        with np.load(cache_path) as cached:
            return (cached["own_indices"], cached["own_offsets"],
                    cached["opp_indices"], cached["opp_offsets"],
                    cached["scores"], cached["buckets"])
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise TrainerError(f"cannot read dataset {path}: {exc}") from exc
    data_len = len(data)
    if data_len < 8 + 4 + 2:
        raise TrainerError(f"{path} is too small to be a koi-dataset file")
    magic, version, group_count = struct.unpack_from("<8sIH", data, 0)
    if magic != b"KOI-DATA":
        raise TrainerError(f"{path} has magic {magic!r}; expected b'KOI-DATA'")
    if version != 2:
        raise TrainerError(f"{path} has dataset version {version}; expected 2 for v4-dual")
    position = 14
    groups: list[str] = []
    unpack_h = _STRUCT_H.unpack_from
    unpack_4h = _STRUCT_4H.unpack_from
    unpack_i = _STRUCT_I.unpack_from
    for _ in range(group_count):
        if position + 2 > data_len:
            raise TrainerError(f"{path} is truncated in the group table")
        length = unpack_h(data, position)[0]
        position += 2
        if position + length > data_len:
            raise TrainerError(f"{path} is truncated in the group table")
        groups.append(data[position : position + length].decode("utf-8", errors="replace"))
        position += length
    expected_groups = [FEATURE_SET.decode(), THREAT_FEATURE_SET.decode()]
    if group_count != 2 or groups != expected_groups:
        raise TrainerError(
            f"{path} has groups {groups!r}; expected {expected_groups!r}"
        )
    if position + 8 > data_len:
        raise TrainerError(f"{path} is truncated before the record count")
    count = struct.unpack_from("<Q", data, position)[0]
    position += 8
    if count > data_len:
        raise TrainerError(f"{path} claims {count} records but is only {data_len} bytes")
    target_count = min(count, limit) if limit else count
    capacity = 32
    own_indices = np.empty(target_count * capacity, dtype=np.int32)
    own_offsets = np.zeros(target_count + 1, dtype=np.int64)
    opp_indices = np.empty(target_count * capacity, dtype=np.int32)
    opp_offsets = np.zeros(target_count + 1, dtype=np.int64)
    scores = np.zeros(target_count, dtype=np.int32)
    buckets = np.zeros(target_count, dtype=np.int64)
    mv = memoryview(data)
    own_written = 0
    opp_written = 0
    loaded = 0
    for row in range(target_count):
        if position + 8 > data_len:
            raise TrainerError(f"{path} ends early at record {row}")
        c0, c1, c2, c3 = unpack_4h(data, position)
        position += 8
        if c0 > capacity or c2 > capacity:
            raise TrainerError(f"{path} record {row} has too many HalfKA indices")
        total_own = c0 + c1
        total_opp = c2 + c3
        value_bytes = (total_own + total_opp) * 2
        if position + value_bytes + 4 > data_len:
            raise TrainerError(f"{path} record {row} is truncated")
        if c0:
            own_indices[own_written : own_written + c0] = np.frombuffer(
                mv, dtype="<u2", count=c0, offset=position
            )
            own_written += c0
        own_offsets[row + 1] = own_written
        if c2:
            opp_indices[opp_written : opp_written + c2] = np.frombuffer(
                mv, dtype="<u2", count=c2, offset=position + total_own * 2
            )
            opp_written += c2
        opp_offsets[row + 1] = opp_written
        position += value_bytes
        scores[row] = unpack_i(data, position)[0]
        position += 4
        buckets[row] = min(7, (32 - min(c0, 32)) // 4)
        loaded = row + 1
    if not limit and position != data_len:
        raise TrainerError(f"{path} has {data_len - position} trailing bytes")
    own_slice = own_indices[:own_written]
    opp_slice = opp_indices[:opp_written]
    if (own_written > 0 and int(own_slice.max()) >= INPUT_UNITS) or (
        opp_written > 0 and int(opp_slice.max()) >= INPUT_UNITS
    ):
        raise TrainerError(f"{path} contains a HalfKA feature index >= {INPUT_UNITS}")
    return (own_slice, own_offsets[: loaded + 1],
            opp_slice, opp_offsets[: loaded + 1],
            scores[:loaded], buckets[:loaded])


def load_binary_dataset(path: pathlib.Path, limit: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a ``koi-dataset-v1`` dataset into flat indices/offsets/scores."""
    if not path.is_file():
        raise TrainerError(f"dataset not found: {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise TrainerError(f"cannot read dataset {path}: {exc}") from exc
    data_len = len(data)
    if data_len < 8 + 4 + 2:
        raise TrainerError(f"{path} is too small to be a koi-dataset-v1 file")
    magic, version, feature_length = struct.unpack_from("<8sIH", data, 0)
    if magic != b"KOI-DATA":
        raise TrainerError(f"{path} has magic {magic!r}; expected b'KOI-DATA'")
    if version != 1:
        raise TrainerError(f"{path} has dataset version {version}; expected 1")
    feature_set = data[14 : 14 + feature_length].decode("utf-8", errors="replace")
    if feature_set != FEATURE_SET.decode():
        raise TrainerError(f"{path} uses feature set {feature_set!r}; expected {FEATURE_SET.decode()!r}")
    header_end = 14 + feature_length + 8
    if header_end > data_len:
        raise TrainerError(f"{path} is truncated before the record count")
    count = struct.unpack_from("<Q", data, 14 + feature_length)[0]
    if count > data_len:
        raise TrainerError(f"{path} claims {count} records but is only {data_len} bytes")
    cache_path = path.with_suffix(path.suffix + ".npz")
    if not limit and cache_path.exists() and cache_path.stat().st_mtime >= path.stat().st_mtime:
        with np.load(cache_path) as cached:
            return cached["indices"], cached["offsets"], cached["scores"]
    target_count = min(count, limit) if limit else count
    indices = np.empty(target_count * 32, dtype=np.int32)
    offsets = np.zeros(target_count + 1, dtype=np.int64)
    scores = np.zeros(target_count, dtype=np.int32)
    mv = memoryview(data)
    unpack_h = _STRUCT_H.unpack_from
    unpack_i = _STRUCT_I.unpack_from
    written = 0
    position = 14 + feature_length + 8
    for row in range(target_count):
        if position + 2 > data_len:
            raise TrainerError(f"{path} ends early at record {row}")
        features = unpack_h(data, position)[0]
        position += 2
        if features > 32:
            raise TrainerError(f"{path} record {row} has {features} features; maximum is 32")
        if position + features * 2 + 4 > data_len:
            raise TrainerError(f"{path} record {row} is truncated")
        if features:
            indices[written : written + features] = np.frombuffer(
                mv, dtype="<u2", count=features, offset=position
            )
            written += features
        position += features * 2
        scores[row] = unpack_i(data, position)[0]
        position += 4
        offsets[row + 1] = written
    if not limit and position != data_len:
        raise TrainerError(f"{path} has {data_len - position} trailing bytes")
    out_indices = indices[:written]
    if written > 0 and int(out_indices.max()) >= INPUT_UNITS:
        raise TrainerError(f"{path} contains a feature index >= {INPUT_UNITS}")
    return out_indices, offsets, scores


def load_binary_dataset_v2(
    path: pathlib.Path, limit: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a ``koi-dataset-v2`` dataset into own/opp indices, offsets, scores, buckets."""
    if not path.is_file():
        raise TrainerError(f"dataset not found: {path}")
    cache_path = path.with_suffix(path.suffix + ".v2.npz")
    if not limit and cache_path.is_file() and cache_path.stat().st_mtime >= path.stat().st_mtime:
        with np.load(cache_path) as cached:
            return (cached["own_indices"], cached["own_offsets"],
                    cached["opp_indices"], cached["opp_offsets"],
                    cached["scores"], cached["buckets"])
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise TrainerError(f"cannot read dataset {path}: {exc}") from exc
    data_len = len(data)
    if data_len < 8 + 4 + 2:
        raise TrainerError(f"{path} is too small to be a koi-dataset-v2 file")
    magic, version, group_count = struct.unpack_from("<8sIH", data, 0)
    if magic != b"KOI-DATA":
        raise TrainerError(f"{path} has magic {magic!r}; expected b'KOI-DATA'")
    if version != 2:
        raise TrainerError(f"{path} has dataset version {version}; expected 2")
    position = 14
    groups: list[str] = []
    unpack_h = _STRUCT_H.unpack_from
    unpack_4h = _STRUCT_4H.unpack_from
    unpack_i = _STRUCT_I.unpack_from
    for _ in range(group_count):
        if position + 2 > data_len:
            raise TrainerError(f"{path} is truncated in the group table")
        length = unpack_h(data, position)[0]
        position += 2
        if position + length > data_len:
            raise TrainerError(f"{path} is truncated in the group table")
        name = data[position : position + length].decode("utf-8", errors="replace")
        position += length
        groups.append(name)
    expected_groups = [FEATURE_SET.decode(), THREAT_FEATURE_SET.decode()]
    if group_count != 2 or groups != expected_groups:
        raise TrainerError(
            f"{path} has groups {groups!r}; expected {expected_groups!r}"
        )
    if position + 8 > data_len:
        raise TrainerError(f"{path} is truncated before the record count")
    count = struct.unpack_from("<Q", data, position)[0]
    position += 8
    if count > data_len:
        raise TrainerError(f"{path} claims {count} records but is only {data_len} bytes")
    target_count = min(count, limit) if limit else count
    capacity = 160  # group A (<= 32) + group B (<= 128) per side
    own_indices = np.empty(target_count * capacity, dtype=np.int32)
    own_offsets = np.zeros(target_count + 1, dtype=np.int64)
    opp_indices = np.empty(target_count * capacity, dtype=np.int32)
    opp_offsets = np.zeros(target_count + 1, dtype=np.int64)
    scores = np.zeros(target_count, dtype=np.int32)
    buckets = np.zeros(target_count, dtype=np.int64)
    mv = memoryview(data)
    own_written = 0
    opp_written = 0
    loaded = 0
    for row in range(target_count):
        if position + 8 > data_len:
            raise TrainerError(f"{path} ends early at record {row}")
        c0, c1, c2, c3 = unpack_4h(data, position)
        position += 8
        total_own = c0 + c1
        total_opp = c2 + c3
        if total_own > capacity or total_opp > capacity:
            raise TrainerError(f"{path} record {row} has too many indices")
        value_bytes = (total_own + total_opp) * 2
        if position + value_bytes + 4 > data_len:
            raise TrainerError(f"{path} record {row} is truncated")
        if total_own:
            own_indices[own_written : own_written + total_own] = np.frombuffer(
                mv, dtype="<u2", count=total_own, offset=position
            )
            own_written += total_own
        own_offsets[row + 1] = own_written
        if total_opp:
            opp_indices[opp_written : opp_written + total_opp] = np.frombuffer(
                mv, dtype="<u2", count=total_opp, offset=position + total_own * 2
            )
            opp_written += total_opp
        opp_offsets[row + 1] = opp_written
        position += value_bytes
        scores[row] = unpack_i(data, position)[0]
        position += 4
        # Group A holds exactly one feature per piece, so its count is the
        # piece count used by the piece-count output buckets.  Deriving the
        # bucket from the combined A+B feature count (the old behavior)
        # selected the wrong head whenever threat features were present.
        buckets[row] = min(7, (32 - min(c0, 32)) // 4)
        loaded = row + 1
    own_offsets = own_offsets[: loaded + 1]
    opp_offsets = opp_offsets[: loaded + 1]
    scores = scores[:loaded]
    buckets = buckets[:loaded]
    if not limit and position != data_len:
        raise TrainerError(f"{path} has {data_len - position} trailing bytes")
    own_slice = own_indices[:own_written]
    opp_slice = opp_indices[:opp_written]
    if (own_written > 0 and int(own_slice.max()) >= V5_INPUT_UNITS) or (
        opp_written > 0 and int(opp_slice.max()) >= V5_INPUT_UNITS
    ):
        raise TrainerError(f"{path} contains a feature index >= {V5_INPUT_UNITS}")
    return (own_slice, own_offsets,
            opp_slice, opp_offsets, scores, buckets)


def load_text_corpus_v5(
    path: pathlib.Path, limit: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a ``FEN;cp`` corpus into own/opp feature packs and buckets for v5."""
    module = _require_dataset_module()
    if not path.is_file():
        raise TrainerError(f"corpus not found: {path}")
    own_rows: list[list[int]] = []
    opp_rows: list[list[int]] = []
    scores: list[int] = []
    buckets: list[int] = []
    try:
        handle_cm = path.open("r", encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise TrainerError(f"cannot open corpus {path}: {exc}") from exc
    with handle_cm as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            parsed = module.parse_row(raw.encode("utf-8", errors="replace"))
            if parsed is None:
                continue
            board, score = parsed
            if abs(int(score)) > module.MAX_ABS_CP:
                continue
            a_own, b_own, a_opp, b_opp = module.encode_record(board)
            own_rows.append([int(value) for value in list(a_own) + list(b_own)])
            opp_rows.append([int(value) for value in list(a_opp) + list(b_opp)])
            scores.append(int(score))
            buckets.append(int(module.output_bucket(board)))
            if limit and len(scores) >= limit:
                break
    if not scores:
        raise TrainerError(f"corpus {path} produced no usable rows")
    own_flat, own_offsets, _ = _pack_rows(own_rows, scores)
    opp_flat, opp_offsets, packed_scores = _pack_rows(opp_rows, scores)
    return (own_flat, own_offsets, opp_flat, opp_offsets, packed_scores,
            np.asarray(buckets, dtype=np.int64))


def _pack_rows(rows: list[list[int]], scores: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    total = 0
    for index, active in enumerate(rows):
        total += len(active)
        offsets[index + 1] = total
    flat = np.fromiter(itertools.chain.from_iterable(rows), dtype=np.int32, count=total)
    return flat, offsets, np.asarray(scores, dtype=np.int32)


def piece_count_buckets(offsets: np.ndarray) -> np.ndarray:
    counts = offsets[1:] - offsets[:-1]
    # Clamp >32-piece records like every other bucket derivation; without the
    # clamp numpy wraps a negative bucket onto output head 7 while the engine
    # plays head 0 for the same position.
    return np.minimum(7, (32 - np.minimum(counts, 32)) // 4).astype(np.int64)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


_MPS_EMBED_MAX_ELEMS = 16 * 1024 * 1024


def _mps_available() -> bool:
    return bool(
        torch is not None
        and hasattr(torch, "backends")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )


def _sync_device(device: "torch.device") -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _empty_device_cache(device: "torch.device") -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _describe_device(device: "torch.device") -> str:
    if device.type == "cuda":
        return f"training device {device} (torch {torch.__version__}, cuda {torch.version.cuda})"
    if device.type == "mps":
        return f"training device {device} (torch {torch.__version__}, Apple Silicon MPS)"
    return f"training device {device} (torch {torch.__version__}, threads {torch.get_num_threads()})"


def _embed_sum_padded_tensor(
    weight: "torch.Tensor",
    indices: "torch.Tensor",
    pad_idx: int,
    *,
    force_gather: bool = False,
) -> "torch.Tensor":
    """Sum feature rows for 2-D indices where ``pad_idx`` denotes padding.

    On Apple Silicon MPS (or when ``force_gather`` is set), avoids
    ``EmbeddingBag(..., per_sample_weights=...)`` CPU fallbacks by running
    native Metal ``F.embedding`` over a single zero padding row in
    memory-bounded chunks.  On CPU/CUDA, uses ``F.embedding_bag(...,
    padding_idx=pad_idx)`` with zero intermediate ``(B, P, H)`` allocation.
    """
    padded_weight = F.pad(weight, (0, 0, 0, 1))
    if not force_gather and indices.device.type != "mps":
        return F.embedding_bag(indices, padded_weight, mode="sum", padding_idx=pad_idx)
    batch_rows, pad_len = indices.shape
    hidden_units = weight.shape[1]
    chunk_rows = max(1, _MPS_EMBED_MAX_ELEMS // max(1, pad_len * hidden_units))
    if batch_rows <= chunk_rows:
        return F.embedding(indices, padded_weight, padding_idx=pad_idx).sum(dim=1)
    parts = [
        F.embedding(indices[start : start + chunk_rows], padded_weight, padding_idx=pad_idx).sum(dim=1)
        for start in range(0, batch_rows, chunk_rows)
    ]
    return torch.cat(parts, dim=0)


def _embed_sum_weighted_mps(
    weight: "torch.Tensor",
    indices: "torch.Tensor",
    per_sample_weights: "torch.Tensor",
) -> "torch.Tensor":
    """MPS-native fallback for callers passing legacy ``per_sample_weights``."""
    batch_rows, pad_len = indices.shape
    hidden_units = weight.shape[1]
    chunk_rows = max(1, _MPS_EMBED_MAX_ELEMS // max(1, pad_len * hidden_units))
    if batch_rows <= chunk_rows:
        gathered = F.embedding(indices, weight)
        return (gathered * per_sample_weights.unsqueeze(-1).to(gathered.dtype)).sum(dim=1)
    parts = []
    for start in range(0, batch_rows, chunk_rows):
        end = start + chunk_rows
        gathered = F.embedding(indices[start:end], weight)
        parts.append(
            (gathered * per_sample_weights[start:end].unsqueeze(-1).to(gathered.dtype)).sum(dim=1)
        )
    return torch.cat(parts, dim=0)


def _feature_sum_single(
    feature_layer: "nn.EmbeddingBag",
    flat: "torch.Tensor",
    weights: "torch.Tensor | None",
    *,
    pad_idx: int,
) -> "torch.Tensor":
    if weights is None:
        return _embed_sum_padded_tensor(feature_layer.weight, flat, pad_idx)
    if flat.device.type == "mps":
        return _embed_sum_weighted_mps(feature_layer.weight, flat, weights)
    return feature_layer(flat, per_sample_weights=weights)


def _feature_sum_dual(
    feature_layer: "nn.EmbeddingBag",
    own_flat: "torch.Tensor",
    own_weights: "torch.Tensor | None",
    opp_flat: "torch.Tensor",
    opp_weights: "torch.Tensor | None",
    *,
    pad_idx: int,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    if own_weights is None and opp_weights is None and own_flat.shape[1] == opp_flat.shape[1]:
        both = torch.cat([own_flat, opp_flat], dim=0)
        both_out = _embed_sum_padded_tensor(feature_layer.weight, both, pad_idx)
        return both_out.chunk(2, dim=0)
    return (
        _feature_sum_single(feature_layer, own_flat, own_weights, pad_idx=pad_idx),
        _feature_sum_single(feature_layer, opp_flat, opp_weights, pad_idx=pad_idx),
    )


def _bucketed_linear(
    inputs: "torch.Tensor",
    output_weight: "torch.Tensor",
    output_bias: "torch.Tensor",
    buckets: "torch.Tensor",
) -> "torch.Tensor":
    """Evaluate all 8 output buckets in one dense GEMM and gather the active bucket."""
    all_scores = F.linear(inputs, output_weight, output_bias)
    return all_scores.gather(1, buckets.to(torch.int64).unsqueeze(1)).squeeze(1)


if nn is not None:

    class KoiNet(nn.Module):
        """EmbeddingBag feature layer plus CReLU pair products and bucket heads."""

        def __init__(self, hidden_units: int) -> None:
            super().__init__()
            if hidden_units < 32 or hidden_units % 2 != 0:
                raise TrainerError("hidden units must be even and at least 32")
            self.hidden_units = hidden_units
            self.half = hidden_units // 2
            self.feature = nn.EmbeddingBag(INPUT_UNITS, hidden_units, mode="sum")
            nn.init.uniform_(self.feature.weight, -0.1, 0.1)
            self.hidden_bias = nn.Parameter(torch.zeros(hidden_units))
            self.output_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, self.half))
            nn.init.uniform_(self.output_weight, -0.05, 0.05)
            self.output_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS))

        def forward(self, flat: torch.Tensor, weights: torch.Tensor | None,
                    buckets: torch.Tensor) -> torch.Tensor:
            hidden = torch.clamp(
                _feature_sum_single(self.feature, flat, weights, pad_idx=INPUT_UNITS)
                + self.hidden_bias,
                0.0,
                1.0,
            )
            pairs = hidden[:, : self.half] * hidden[:, self.half :]
            return _bucketed_linear(pairs, self.output_weight, self.output_bias, buckets)

    class KoiNetV4Dual(nn.Module):
        """Dual-perspective HalfKA (``[9216 -> H]x2 -> 8``) with intra-perspective CReLU pairs."""

        def __init__(self, hidden_units: int) -> None:
            super().__init__()
            if hidden_units < 32 or hidden_units % 2 != 0:
                raise TrainerError("hidden units must be even and at least 32")
            self.hidden_units = hidden_units
            self.half = hidden_units // 2
            self.feature = nn.EmbeddingBag(INPUT_UNITS, hidden_units, mode="sum")
            nn.init.uniform_(self.feature.weight, -0.1, 0.1)
            self.hidden_bias = nn.Parameter(torch.zeros(hidden_units))
            self.output_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, hidden_units))
            nn.init.uniform_(self.output_weight, -0.05, 0.05)
            self.output_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS))

        def forward(self, own_flat: torch.Tensor, own_weights: torch.Tensor | None,
                    opp_flat: torch.Tensor, opp_weights: torch.Tensor | None,
                    buckets: torch.Tensor) -> torch.Tensor:
            own_sum, opp_sum = _feature_sum_dual(
                self.feature, own_flat, own_weights, opp_flat, opp_weights, pad_idx=INPUT_UNITS
            )
            own = torch.clamp(own_sum + self.hidden_bias, 0.0, 1.0)
            opp = torch.clamp(opp_sum + self.hidden_bias, 0.0, 1.0)
            own_pairs = own[:, : self.half] * own[:, self.half :]
            opp_pairs = opp[:, : self.half] * opp[:, self.half :]
            both_pairs = torch.cat([own_pairs, opp_pairs], dim=1)
            return _bucketed_linear(both_pairs, self.output_weight, self.output_bias, buckets)

    class KoiNetV5(nn.Module):
        """Shared feature layer for both perspectives, full-width cross pairs, L1 head."""

        def __init__(self, hidden_units: int, l1_units: int = V5_L1_UNITS) -> None:
            super().__init__()
            if hidden_units < 32 or hidden_units % 2 != 0:
                raise TrainerError("hidden units must be even and at least 32")
            if l1_units < 8 or l1_units > 128:
                raise TrainerError("L1 units must be between 8 and 128")
            self.hidden_units = hidden_units
            self.l1_units = l1_units
            self.feature = nn.EmbeddingBag(V5_INPUT_UNITS, hidden_units, mode="sum")
            nn.init.uniform_(self.feature.weight, -0.1, 0.1)
            self.hidden_bias = nn.Parameter(torch.zeros(hidden_units))
            self.l1_weight = nn.Parameter(torch.empty(l1_units, hidden_units))
            # The pair products are small (roughly 0.05 rms), so the default
            # +-0.05 init leaves the L1 pre-activations near zero and the head
            # cannot move the score.  Scale the init so a freshly built head
            # already produces unit-variance activations.
            nn.init.uniform_(self.l1_weight, -34.0 / math.sqrt(hidden_units),
                             34.0 / math.sqrt(hidden_units))
            self.l1_bias = nn.Parameter(torch.zeros(l1_units))
            self.output_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, l1_units))
            # Predictions start within a couple of target units instead of at
            # zero, which is what the integer export can actually represent.
            nn.init.uniform_(self.output_weight, -0.9, 0.9)
            self.output_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS))

        def forward(self, own_flat, own_weights, opp_flat, opp_weights, buckets):
            # The exported integer net clamps activations to 0..127 after
            # shifting, so the training forward keeps the same [0, 1] range.
            own_sum, opp_sum = _feature_sum_dual(
                self.feature, own_flat, own_weights, opp_flat, opp_weights, pad_idx=V5_INPUT_UNITS
            )
            own = torch.clamp(own_sum + self.hidden_bias, 0.0, 1.0)
            opp = torch.clamp(opp_sum + self.hidden_bias, 0.0, 1.0)
            pairs = own * opp
            l1 = torch.clamp(F.linear(pairs, self.l1_weight, self.l1_bias), 0.0, 1.0)
            return _bucketed_linear(l1, self.output_weight, self.output_bias, buckets)

    class KoiNetV6(nn.Module):
        """v5 plus an antisymmetric ``own - opp`` channel in the L1 head.

        The pair-only v5 head is invariant under swapping the own and opponent
        perspectives, so it cannot represent which side the evaluation favors.
        The diff channel is negated by that swap, which lets the head be
        antisymmetric.
        """

        def __init__(self, hidden_units: int, l1_units: int = V5_L1_UNITS) -> None:
            super().__init__()
            if hidden_units < 32 or hidden_units % 2 != 0:
                raise TrainerError("hidden units must be even and at least 32")
            if l1_units < 8 or l1_units > 128:
                raise TrainerError("L1 units must be between 8 and 128")
            self.hidden_units = hidden_units
            self.l1_units = l1_units
            self.feature = nn.EmbeddingBag(V5_INPUT_UNITS, hidden_units, mode="sum")
            nn.init.uniform_(self.feature.weight, -0.1, 0.1)
            self.hidden_bias = nn.Parameter(torch.zeros(hidden_units))
            self.l1_weight = nn.Parameter(torch.empty(l1_units, hidden_units))
            # The pair products are small (roughly 0.05 rms), so the default
            # +-0.05 init leaves the L1 pre-activations near zero and the head
            # cannot move the score.  Scale the init so a freshly built head
            # already produces unit-variance activations.
            nn.init.uniform_(self.l1_weight, -34.0 / math.sqrt(hidden_units),
                             34.0 / math.sqrt(hidden_units))
            self.l1_diff_weight = nn.Parameter(torch.empty(l1_units, hidden_units))
            # The diff channel is not on the pair-product scale: measured on the
            # real corpus, the pair-part L1 pre-activation sigma is 1.039 while
            # the diff part is 4.243 (diff rms 4.07x the pair rms).  Reusing the
            # pair +-34/sqrt(hidden) init would start the L1 layer ~90% outside
            # [0, 1] and train it into a near-binary layer, so scale the diff
            # init by 1/4.07; both channels then start near unit pre-activation
            # sigma.  quantize_v6 still skips the /127 the pair head uses.
            nn.init.uniform_(self.l1_diff_weight,
                             -(34.0 / 4.07) / math.sqrt(hidden_units),
                             (34.0 / 4.07) / math.sqrt(hidden_units))
            self.l1_bias = nn.Parameter(torch.zeros(l1_units))
            self.output_weight = nn.Parameter(torch.empty(OUTPUT_BUCKETS, l1_units))
            # Predictions start within a couple of target units instead of at
            # zero, which is what the integer export can actually represent.
            nn.init.uniform_(self.output_weight, -0.9, 0.9)
            self.output_bias = nn.Parameter(torch.zeros(OUTPUT_BUCKETS))

        def forward(self, own_flat, own_weights, opp_flat, opp_weights, buckets):
            own_sum, opp_sum = _feature_sum_dual(
                self.feature, own_flat, own_weights, opp_flat, opp_weights, pad_idx=V5_INPUT_UNITS
            )
            own = torch.clamp(own_sum + self.hidden_bias, 0.0, 1.0)
            opp = torch.clamp(opp_sum + self.hidden_bias, 0.0, 1.0)
            pairs = own * opp
            diff = own - opp
            l1 = torch.clamp(
                F.linear(pairs, self.l1_weight, self.l1_bias)
                + F.linear(diff, self.l1_diff_weight),
                0.0,
                1.0,
            )
            return _bucketed_linear(l1, self.output_weight, self.output_bias, buckets)

else:  # pragma: no cover - only without PyTorch

    class KoiNet:  # type: ignore[no-redef]
        def __init__(self, hidden_units: int) -> None:
            raise TrainerError("PyTorch is required for training; install torch")

    class KoiNetV4Dual:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:  # noqa: ARG002
            raise TrainerError("PyTorch is required for training; install torch")

    class KoiNetV5:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:  # noqa: ARG002
            raise TrainerError("PyTorch is required for training; install torch")

    class KoiNetV6:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:  # noqa: ARG002
            raise TrainerError("PyTorch is required for training; install torch")


def _prepack_padded(indices: np.ndarray, offsets: np.ndarray,
                    pad_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized conversion of CSR (indices, offsets) into (N, pad_length) arrays."""
    count = offsets.size - 1
    flat = np.zeros((count, pad_length), dtype=np.int64)
    weights = np.zeros((count, pad_length), dtype=np.float32)
    if count == 0 or indices.size == 0:
        return flat, weights
    lengths = (offsets[1:] - offsets[:-1]).astype(np.int64)
    row_idx = np.repeat(np.arange(count, dtype=np.int64), lengths)
    col_idx = np.arange(indices.size, dtype=np.int64) - np.repeat(offsets[:-1], lengths)
    valid = col_idx < pad_length
    if not np.all(valid):
        row_idx = row_idx[valid]
        col_idx = col_idx[valid]
        flat[row_idx, col_idx] = indices[valid]
    else:
        flat[row_idx, col_idx] = indices
    weights[row_idx, col_idx] = 1.0
    return flat, weights


def _prepack_padded_idx(indices: np.ndarray, offsets: np.ndarray,
                        pad_length: int, pad_idx: int) -> np.ndarray:
    """Compact int32 CSR -> (N, pad_length) packing using ``pad_idx`` for padding.

    Uses 4 bytes per slot (vs 12 bytes for int64 + float32 weight masks),
    cutting Apple Silicon unified-memory footprint and gather bandwidth by 3x.
    """
    count = offsets.size - 1
    flat = np.full((count, pad_length), pad_idx, dtype=np.int32)
    if count == 0 or indices.size == 0:
        return flat
    lengths = (offsets[1:] - offsets[:-1]).astype(np.int64)
    row_idx = np.repeat(np.arange(count, dtype=np.int64), lengths)
    col_idx = np.arange(indices.size, dtype=np.int64) - np.repeat(offsets[:-1], lengths)
    valid = col_idx < pad_length
    if not np.all(valid):
        flat[row_idx[valid], col_idx[valid]] = indices[valid].astype(np.int32, copy=False)
    else:
        flat[row_idx, col_idx] = indices.astype(np.int32, copy=False)
    return flat


class TensorBatcher:
    """Zero-copy device-resident batcher for Apple Silicon MPS unified memory / CUDA.

    Stages compact ``int32`` padded feature arrays, ``int32`` buckets, and
    ``float32`` targets on ``device`` once when they fit inside
    ``device_cache_mb``, eliminating per-batch CPU indexing and host-to-device
    transfers.  Falls back transparently to streaming host batches otherwise.
    """

    def __init__(
        self,
        *,
        own_flat: np.ndarray | None,
        opp_flat: np.ndarray | None,
        buckets: np.ndarray,
        targets: np.ndarray,
        device: "torch.device",
        device_cache_mb: int = 1536,
    ) -> None:
        self.device = device
        self.dual = opp_flat is not None
        self.resident = False
        self._own_dev = None
        self._opp_dev = None
        self._buckets_dev = None
        self._targets_dev = None
        if own_flat is None or device.type not in ("mps", "cuda") or device_cache_mb <= 0:
            return
        buckets_i32 = np.asarray(buckets, dtype=np.int32)
        targets_f32 = np.asarray(targets, dtype=np.float32)
        total_bytes = own_flat.nbytes + buckets_i32.nbytes + targets_f32.nbytes
        if opp_flat is not None:
            total_bytes += opp_flat.nbytes
        if total_bytes > device_cache_mb * 1024 * 1024:
            return
        self._own_dev = torch.from_numpy(np.ascontiguousarray(own_flat)).to(device)
        if opp_flat is not None:
            self._opp_dev = torch.from_numpy(np.ascontiguousarray(opp_flat)).to(device)
        self._buckets_dev = torch.from_numpy(np.ascontiguousarray(buckets_i32)).to(device)
        self._targets_dev = torch.from_numpy(np.ascontiguousarray(targets_f32)).to(device)
        self.resident = True
        log(f"staged {total_bytes / (1024.0 * 1024.0):.1f} MiB of int32 tensors on {device}")

    def iter_single(self, order: np.ndarray, batch_size: int):
        assert self.resident and not self.dual
        order_t = torch.from_numpy(np.ascontiguousarray(order, dtype=np.int64)).to(self.device)
        for start in range(0, order_t.numel(), batch_size):
            idx = order_t[start : start + batch_size]
            yield (
                self._own_dev.index_select(0, idx),
                None,
                self._buckets_dev.index_select(0, idx),
                self._targets_dev.index_select(0, idx),
            )

    def iter_dual(self, order: np.ndarray, batch_size: int):
        assert self.resident and self.dual
        order_t = torch.from_numpy(np.ascontiguousarray(order, dtype=np.int64)).to(self.device)
        for start in range(0, order_t.numel(), batch_size):
            idx = order_t[start : start + batch_size]
            yield (
                self._own_dev.index_select(0, idx),
                None,
                self._opp_dev.index_select(0, idx),
                None,
                self._buckets_dev.index_select(0, idx),
                self._targets_dev.index_select(0, idx),
            )


def _autocast_context(device: "torch.device", enabled: bool):
    if enabled and device.type in ("mps", "cuda"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _build_adamw(params, *, lr: float, weight_decay: float, device: "torch.device"):
    kwargs: dict = {"lr": lr, "weight_decay": weight_decay}
    if device.type in ("cuda", "mps") and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (RuntimeError, ValueError):
            pass
    return torch.optim.AdamW(params, **kwargs)


def batches(indices: np.ndarray, offsets: np.ndarray, buckets: np.ndarray,
            targets: np.ndarray, order: np.ndarray, batch_size: int, pad_length: int,
            prepacked: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None):
    if prepacked is not None:
        targets_f32 = np.asarray(targets, dtype=np.float32)
        buckets_i32 = np.asarray(buckets, dtype=np.int32)
        if isinstance(prepacked, np.ndarray):
            for start in range(0, order.size, batch_size):
                rows = order[start : start + batch_size]
                yield (
                    torch.from_numpy(prepacked[rows]),
                    None,
                    torch.from_numpy(buckets_i32[rows]),
                    torch.from_numpy(targets_f32[rows]),
                )
            return
        all_flat, all_weights = prepacked
        for start in range(0, order.size, batch_size):
            rows = order[start : start + batch_size]
            yield (
                torch.from_numpy(all_flat[rows]),
                torch.from_numpy(all_weights[rows]),
                torch.from_numpy(buckets_i32[rows]),
                torch.from_numpy(targets_f32[rows]),
            )
        return
    for start in range(0, order.size, batch_size):
        rows = order[start : start + batch_size]
        lengths = (offsets[rows + 1] - offsets[rows]).astype(np.int64)
        flat = np.zeros((rows.size, pad_length), dtype=np.int64)
        weights = np.zeros((rows.size, pad_length), dtype=np.float32)
        for row, sample in enumerate(rows):
            begin = offsets[sample]
            end = offsets[sample + 1]
            flat[row, : lengths[row]] = indices[begin:end]
            weights[row, : lengths[row]] = 1.0
        yield (
            torch.from_numpy(flat),
            torch.from_numpy(weights),
            torch.from_numpy(buckets[rows]),
            torch.from_numpy(targets[rows].astype(np.float32)),
        )


def validate(model: "KoiNet", indices: np.ndarray, offsets: np.ndarray,
             buckets: np.ndarray, scores: np.ndarray, order: np.ndarray,
             batch_size: int, pad_length: int, device=None,
             prepacked: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
             batcher: TensorBatcher | None = None) -> np.ndarray:
    model.eval()
    prediction = np.empty(order.size, dtype=np.float64)
    position = 0
    iterator = (
        batcher.iter_single(order, batch_size)
        if batcher is not None and batcher.resident and device is not None and device == batcher.device
        else batches(indices, offsets, buckets, scores, order, batch_size, pad_length,
                     prepacked=prepacked)
    )
    use_resident = batcher is not None and batcher.resident and device is not None and device == batcher.device
    with torch.no_grad():
        for flat, weights, batch_buckets, _ in iterator:
            if device is not None and not use_resident:
                flat = flat.to(device)
                if weights is not None:
                    weights = weights.to(device)
                batch_buckets = batch_buckets.to(device)
            value = model(flat, weights, batch_buckets)
            prediction[position : position + flat.shape[0]] = value.detach().float().cpu().numpy()
            position += flat.shape[0]
    return prediction * TARGET_SCALE


def batches_dual(own_indices, own_offsets, opp_indices, opp_offsets, buckets, targets,
                 order, batch_size, pad_length,
                 prepacked_dual: (
                     tuple[np.ndarray, np.ndarray]
                     | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
                     | None
                 ) = None):
    if prepacked_dual is not None:
        targets_f32 = np.asarray(targets, dtype=np.float32)
        buckets_i32 = np.asarray(buckets, dtype=np.int32)
        if len(prepacked_dual) == 2:
            all_own_flat, all_opp_flat = prepacked_dual
            for start in range(0, order.size, batch_size):
                rows = order[start : start + batch_size]
                yield (
                    torch.from_numpy(all_own_flat[rows]),
                    None,
                    torch.from_numpy(all_opp_flat[rows]),
                    None,
                    torch.from_numpy(buckets_i32[rows]),
                    torch.from_numpy(targets_f32[rows]),
                )
            return
        all_own_flat, all_own_w, all_opp_flat, all_opp_w = prepacked_dual
        for start in range(0, order.size, batch_size):
            rows = order[start : start + batch_size]
            yield (
                torch.from_numpy(all_own_flat[rows]),
                torch.from_numpy(all_own_w[rows]),
                torch.from_numpy(all_opp_flat[rows]),
                torch.from_numpy(all_opp_w[rows]),
                torch.from_numpy(buckets_i32[rows]),
                torch.from_numpy(targets_f32[rows]),
            )
        return
    for start in range(0, order.size, batch_size):
        rows = order[start : start + batch_size]
        own_flat = np.zeros((rows.size, pad_length), dtype=np.int64)
        own_weights = np.zeros((rows.size, pad_length), dtype=np.float32)
        opp_flat = np.zeros((rows.size, pad_length), dtype=np.int64)
        opp_weights = np.zeros((rows.size, pad_length), dtype=np.float32)
        for row, sample in enumerate(rows):
            own_begin, own_end = own_offsets[sample], own_offsets[sample + 1]
            opp_begin, opp_end = opp_offsets[sample], opp_offsets[sample + 1]
            own_flat[row, : own_end - own_begin] = own_indices[own_begin:own_end]
            own_weights[row, : own_end - own_begin] = 1.0
            opp_flat[row, : opp_end - opp_begin] = opp_indices[opp_begin:opp_end]
            opp_weights[row, : opp_end - opp_begin] = 1.0
        yield (torch.from_numpy(own_flat), torch.from_numpy(own_weights),
               torch.from_numpy(opp_flat), torch.from_numpy(opp_weights),
               torch.from_numpy(buckets[rows]),
               torch.from_numpy(targets[rows].astype(np.float32)))


def validate_v5(model, own_indices, own_offsets, opp_indices, opp_offsets, buckets,
                scores, order, batch_size, pad_length, device=None,
                prepacked_dual=None, batcher: TensorBatcher | None = None) -> np.ndarray:
    model.eval()
    prediction = np.empty(order.size, dtype=np.float64)
    position = 0
    use_resident = batcher is not None and batcher.resident and device is not None and device == batcher.device
    iterator = (
        batcher.iter_dual(order, batch_size)
        if use_resident
        else batches_dual(own_indices, own_offsets, opp_indices, opp_offsets, buckets, scores,
                          order, batch_size, pad_length, prepacked_dual=prepacked_dual)
    )
    with torch.no_grad():
        for own_flat, own_weights, opp_flat, opp_weights, batch_buckets, _ in iterator:
            if device is not None and not use_resident:
                own_flat = own_flat.to(device)
                if own_weights is not None:
                    own_weights = own_weights.to(device)
                opp_flat = opp_flat.to(device)
                if opp_weights is not None:
                    opp_weights = opp_weights.to(device)
                batch_buckets = batch_buckets.to(device)
            value = model(own_flat, own_weights, opp_flat, opp_weights, batch_buckets)
            prediction[position : position + own_flat.shape[0]] = value.detach().float().cpu().numpy()
            position += own_flat.shape[0]
    return prediction * TARGET_SCALE


def load_nnue_v4_float_params(path: pathlib.Path) -> dict[str, np.ndarray | int]:
    """Load a v4 or v4-dual .nnue container and dequantize to float64 model units."""
    data = path.read_bytes()
    if len(data) < 76:
        raise TrainerError(f"{path} is too small to be a KOI-NNUE container")
    (magic, version, input_units, hidden_units, output_buckets, layer3,
     hidden_shift, output_shift, q_len, f_len, payload_len) = struct.unpack_from(
        "<8sIIIIIBB2xHHQ", data, 0
    )
    if magic != MAGIC or version not in (VERSION, V8_VERSION):
        raise TrainerError(f"{path} is not a v4/v8 KOI-NNUE container (version={version})")
    if input_units != INPUT_UNITS or output_buckets != OUTPUT_BUCKETS:
        raise TrainerError(f"{path} has incompatible dimensions ({input_units}, {hidden_units}, {output_buckets})")
    if hidden_units < 2 or hidden_units % 2 != 0:
        raise TrainerError(f"{path} has invalid hidden_units={hidden_units}")
    if layer3 not in (0, 2):
        raise TrainerError(f"{path} has unsupported layer_sizes[3]={layer3}")
    offset = 76 + q_len + f_len
    if offset + payload_len > len(data):
        raise TrainerError(f"{path} is truncated before the end of its payload")
    payload = data[offset : offset + payload_len]
    head_inputs = hidden_units if layer3 == 2 else (hidden_units // 2)
    fw_count = input_units * hidden_units
    hb_count = hidden_units
    ow_count = output_buckets * head_inputs
    ob_count = output_buckets
    expected_payload_len = fw_count * 2 + hb_count * 4 + ow_count + ob_count * 4
    if payload_len != expected_payload_len:
        raise TrainerError(
            f"{path} payload length {payload_len} does not match expected {expected_payload_len}"
        )
    expected_digest = data[44:76]
    if hashlib.sha256(payload).digest() != expected_digest:
        raise TrainerError(f"{path} payload SHA-256 checksum mismatch")
    pos = 0
    fw_q = np.frombuffer(payload, dtype="<i2", count=fw_count, offset=pos).reshape(input_units, hidden_units)
    pos += fw_count * 2
    hb_q = np.frombuffer(payload, dtype="<i4", count=hb_count, offset=pos)
    pos += hb_count * 4
    ow_q = np.frombuffer(payload, dtype="<i1", count=ow_count, offset=pos).reshape(output_buckets, head_inputs)
    pos += ow_count
    ob_q = np.frombuffer(payload, dtype="<i4", count=ob_count, offset=pos)

    scale = float(2 ** hidden_shift)
    out_scale = float(2 ** output_shift)
    return {
        "hidden_units": int(hidden_units),
        "layer3": int(layer3),
        "hidden_shift": int(hidden_shift),
        "output_shift": int(output_shift),
        "feature_weight": fw_q.astype(np.float64) / scale,
        "hidden_bias": hb_q.astype(np.float64) / scale,
        "output_weight": ow_q.astype(np.float64) * (scale * scale) / (TARGET_SCALE * out_scale),
        "output_bias": ob_q.astype(np.float64) / (TARGET_SCALE * out_scale),
    }


def init_model_from_nnue_files(
    model, paths: list[pathlib.Path], *, dual: bool = False, dual_opp_scale: float = 0.25
) -> None:
    """Warm-start KoiNet or KoiNetV4Dual from one or more v4/v4-dual .nnue containers (weight soup)."""
    loaded = [load_nnue_v4_float_params(pathlib.Path(p)) for p in paths]
    hidden_units = model.hidden_units
    for item, p in zip(loaded, paths):
        if item["hidden_units"] != hidden_units:
            raise TrainerError(
                f"{p} has hidden_units={item['hidden_units']}, expected {hidden_units}"
            )
    fw = np.mean([item["feature_weight"] for item in loaded], axis=0)
    hb = np.mean([item["hidden_bias"] for item in loaded], axis=0)
    ob = np.mean([item["output_bias"] for item in loaded], axis=0)
    half = hidden_units // 2
    ow_list = []
    for item in loaded:
        ow = item["output_weight"]
        if not dual:
            if ow.shape[1] == hidden_units:
                ow = ow[:, :half] - ow[:, half:]
            ow_list.append(ow)
        else:
            if ow.shape[1] == half:
                own_part = ow * (1.0 - dual_opp_scale)
                opp_part = -ow * dual_opp_scale
                ow = np.concatenate([own_part, opp_part], axis=1)
            ow_list.append(ow)
    ow_mean = np.mean(ow_list, axis=0)
    with torch.no_grad():
        model.feature.weight.copy_(torch.from_numpy(fw.astype(np.float32)))
        model.hidden_bias.copy_(torch.from_numpy(hb.astype(np.float32)))
        model.output_weight.copy_(torch.from_numpy(ow_mean.astype(np.float32)))
        model.output_bias.copy_(torch.from_numpy(ob.astype(np.float32)))


def compute_training_loss(prediction: torch.Tensor, batch_targets: torch.Tensor,
                          loss_name: str, wdl_scale: float, wdl_power: float,
                          smooth_l1_fn) -> torch.Tensor:
    """Compute either SmoothL1 loss or WDL Sigmoid power loss."""
    if loss_name == "wdl-sigmoid":
        k = TARGET_SCALE / max(wdl_scale, 1.0)
        pred_wdl = torch.sigmoid(prediction * k)
        target_wdl = torch.sigmoid(batch_targets * k)
        return torch.mean(torch.abs(pred_wdl - target_wdl) ** wdl_power)
    return smooth_l1_fn(prediction, batch_targets)


# ---------------------------------------------------------------------------
# Quantization and the integer reference
# ---------------------------------------------------------------------------


def quantize_v4(model: "KoiNet", hidden_shift: int, output_shift: int) -> dict:
    """Fixed-point quantization with explicit shifts (container version 4)."""
    scale = float(2**hidden_shift)
    feature = model.feature.weight.detach().cpu().numpy().astype(np.float64)
    hidden_bias = model.hidden_bias.detach().cpu().numpy().astype(np.float64)
    output_weight = model.output_weight.detach().cpu().numpy().astype(np.float64)
    output_bias = model.output_bias.detach().cpu().numpy().astype(np.float64)

    feature_q = np.clip(np.rint(feature * scale), -W1_LIMIT, W1_LIMIT).astype(np.int64)
    hidden_bias_q = np.rint(hidden_bias * scale).astype(np.int64)
    output_q = np.clip(
        np.rint(output_weight * TARGET_SCALE * (2.0**output_shift) / (scale * scale)),
        -W2_LIMIT,
        W2_LIMIT,
    ).astype(np.int64)
    output_bias_q = np.rint(output_bias * TARGET_SCALE * (2.0**output_shift)).astype(np.int64)
    return {
        "feature_weights": feature_q,
        "hidden_bias": hidden_bias_q,
        "output_weights": output_q,
        "output_bias": output_bias_q,
        "hidden_shift": hidden_shift,
        "output_shift": output_shift,
    }


def quantize_v5(model, hidden_shift: int, l1_shift: int) -> dict:
    scale = float(2**hidden_shift)
    l1_scale = float(2**l1_shift)
    feature = model.feature.weight.detach().cpu().numpy().astype(np.float64)
    hidden_bias = model.hidden_bias.detach().cpu().numpy().astype(np.float64)
    l1_weight = model.l1_weight.detach().cpu().numpy().astype(np.float64)
    l1_bias = model.l1_bias.detach().cpu().numpy().astype(np.float64)
    feature_q = np.clip(np.rint(feature * scale), -W1_LIMIT, W1_LIMIT).astype(np.int64)
    hidden_bias_q = np.rint(hidden_bias * scale).astype(np.int64)
    l1_weight_q = np.clip(np.rint(l1_weight * l1_scale / 127.0), -L1_LIMIT,
                          L1_LIMIT).astype(np.int64)
    l1_bias_q = np.rint(l1_bias * 127.0 * l1_scale).astype(np.int64)
    return {"feature_weights": feature_q, "hidden_bias": hidden_bias_q,
            "l1_weights": l1_weight_q, "l1_bias": l1_bias_q,
            "hidden_shift": hidden_shift, "l1_shift": l1_shift}


def quantize_v6(model, hidden_shift: int, l1_shift: int, l1_diff_shift: int) -> dict:
    """v5 quantization plus the antisymmetric diff head (container version 6).

    The pair channel (shift ``sp = l1_shift``) and the diff channel (shift
    ``sd = l1_diff_shift``) quantize on independent integer scales.  In
    training units ``pairs_f`` is in [0, 1] and ``diff_f`` in [-1, 1], so:

        l1_weights_q      = clip(rint(l1_weights_f * 2^sp / 127), +-127)
        l1_diff_weights_q = clip(rint(l1_diff_weights_f * 2^sd), +-127)
        l1_bias_q         = rint(l1_bias_f * 127)

    ``(pairs_int @ l1_weights_q.T) >> sp`` and
    ``(diff_int @ l1_diff_weights_q.T) >> sd`` both land on the ``127 * l1_pre``
    integer scale, where ``l1_bias_q`` is added; the diff weights skip the /127
    the pair weights use because a full pair product is 127x a full difference.
    A shared shift would round the pair weights with a 127/2^sp step (30.26%
    of pair weights hit zero at sp = 8) while being 127x too coarse for the
    diff weights, so the two shifts are separate.
    """
    scale = float(2**hidden_shift)
    pair_scale = float(2**l1_shift)
    diff_scale = float(2**l1_diff_shift)
    feature = model.feature.weight.detach().cpu().numpy().astype(np.float64)
    hidden_bias = model.hidden_bias.detach().cpu().numpy().astype(np.float64)
    l1_weight = model.l1_weight.detach().cpu().numpy().astype(np.float64)
    l1_diff_weight = model.l1_diff_weight.detach().cpu().numpy().astype(np.float64)
    l1_bias = model.l1_bias.detach().cpu().numpy().astype(np.float64)
    feature_q = np.clip(np.rint(feature * scale), -W1_LIMIT, W1_LIMIT).astype(np.int64)
    hidden_bias_q = np.rint(hidden_bias * scale).astype(np.int64)
    l1_weight_q = np.clip(np.rint(l1_weight * pair_scale / 127.0), -L1_LIMIT,
                          L1_LIMIT).astype(np.int64)
    l1_diff_weight_q = np.clip(np.rint(l1_diff_weight * diff_scale), -L1_LIMIT,
                               L1_LIMIT).astype(np.int64)
    l1_bias_q = np.rint(l1_bias * 127.0).astype(np.int64)
    return {"feature_weights": feature_q, "hidden_bias": hidden_bias_q,
            "l1_weights": l1_weight_q, "l1_diff_weights": l1_diff_weight_q,
            "l1_bias": l1_bias_q, "hidden_shift": hidden_shift,
            "l1_shift": l1_shift, "l1_diff_shift": l1_diff_shift}


def _sparse_hidden_crelu(
    weight: np.ndarray,
    bias: np.ndarray,
    indices: np.ndarray,
    offsets: np.ndarray,
    samples: np.ndarray,
    hidden_units: int,
) -> np.ndarray:
    """Vectorized ``np.add.reduceat`` sparse sum + int32/CReLU clamp (bit-exact int64)."""
    count = int(samples.size)
    if count == 0:
        return np.empty((0, hidden_units), dtype=np.int64)
    weight_i64 = np.asarray(weight, dtype=np.int64).reshape(-1, hidden_units)
    bias_i64 = np.asarray(bias, dtype=np.int64).reshape(1, hidden_units)
    hidden = np.broadcast_to(bias_i64, (count, hidden_units)).copy()
    # Keep intermediate gathered buffer <= ~64 MiB regardless of hidden width.
    chunk_rows = max(64, (8 * 1024 * 1024) // max(1, hidden_units * 32))
    for start in range(0, count, chunk_rows):
        end_pos = min(count, start + chunk_rows)
        chunk_samples = samples[start:end_pos]
        begins = offsets[chunk_samples]
        ends = offsets[chunk_samples + 1]
        lengths = ends - begins
        non_empty = np.flatnonzero(lengths > 0)
        if non_empty.size == 0:
            continue
        ne_begins = begins[non_empty]
        ne_lengths = lengths[non_empty]
        total_active = int(ne_lengths.sum())
        cum = np.empty(ne_lengths.size, dtype=np.int64)
        cum[0] = 0
        if ne_lengths.size > 1:
            np.cumsum(ne_lengths[:-1], out=cum[1:])
        gather_pos = np.arange(total_active, dtype=np.int64) + np.repeat(ne_begins - cum, ne_lengths)
        gathered = weight_i64[indices[gather_pos]]
        hidden[start + non_empty] += np.add.reduceat(gathered, cum, axis=0)
    np.clip(hidden, INT32_MIN, INT32_MAX, out=hidden)
    np.clip(hidden, 0, 127, out=hidden)
    return hidden


def hidden_activations_dual(params, own_indices, own_offsets, opp_indices, opp_offsets,
                            samples, hidden_units):
    weight = np.asarray(params["feature_weights"], dtype=np.int64).reshape(
        V5_INPUT_UNITS, hidden_units
    )
    bias = params["hidden_bias"]
    own = _sparse_hidden_crelu(weight, bias, own_indices, own_offsets, samples, hidden_units)
    opp = _sparse_hidden_crelu(weight, bias, opp_indices, opp_offsets, samples, hidden_units)
    return own, opp


def integer_scores_v5(params, own, opp, buckets):
    pairs = own * opp
    l1 = pairs @ params["l1_weights"].T + params["l1_bias"]
    l1 >>= params["l1_shift"]
    l1 = np.clip(l1, 0, 127)
    output = params["output_bias"][buckets] + (l1 * params["output_weights"][buckets]).sum(axis=1)
    return output >> params["output_shift"]


def integer_scores_v6(params, own, opp, buckets):
    """Integer v6 forward: pair plus diff channel and the bucket head.

    ``params["l1_diff_shift"]`` mirrors the v6 container byte semantics: a
    nonzero value is the split head
    ``(pairs @ pair_w.T >> sp) + (diff @ diff_w.T >> sd) + bias`` and
    0/absent keeps the legacy combined ``(pair_sum + diff_sum + bias) >> sp``
    used by the pre-split containers.  Every product accumulates in int64 and
    Python ``>>`` floors negative values, matching the C++ int64 arithmetic
    shift bit for bit.
    """
    pairs = own * opp
    diff = own - opp
    pair_sum = pairs @ params["l1_weights"].T
    diff_sum = diff @ params["l1_diff_weights"].T
    diff_shift = params.get("l1_diff_shift") or 0
    if diff_shift:
        pair_term = pair_sum >> params["l1_shift"]
        diff_term = diff_sum >> diff_shift
        pre = pair_term + diff_term + params["l1_bias"]
    else:
        pre = (pair_sum + diff_sum + params["l1_bias"]) >> params["l1_shift"]
    l1 = np.clip(pre, 0, 127)
    output = params["output_bias"][buckets] + (l1 * params["output_weights"][buckets]).sum(axis=1)
    return output >> params["output_shift"]


def l1_saturation_v6(params, own, opp) -> float:
    """Fraction of quantized v6 L1 units clipped to 0 or 127 on the sample.

    Uses the same split/legacy branch as :func:`integer_scores_v6`.
    """
    pairs = own * opp
    diff = own - opp
    pair_sum = pairs @ params["l1_weights"].T
    diff_sum = diff @ params["l1_diff_weights"].T
    diff_shift = params.get("l1_diff_shift") or 0
    if diff_shift:
        pre = ((pair_sum >> params["l1_shift"])
               + (diff_sum >> diff_shift) + params["l1_bias"])
    else:
        pre = (pair_sum + diff_sum + params["l1_bias"]) >> params["l1_shift"]
    l1 = np.clip(pre, 0, 127)
    return float(np.mean((l1 == 0) | (l1 == 127)))


def saturation_fractions_v5(params) -> tuple[float, float, float]:
    w1 = float(np.mean(np.abs(params["feature_weights"]) >= W1_LIMIT))
    l1 = float(np.mean(np.abs(params["l1_weights"]) >= L1_LIMIT))
    w2 = float(np.mean(np.abs(params["output_weights"]) >= L1_LIMIT))
    return w1, l1, w2


def saturation_fractions_v6(params) -> tuple[float, float, float, float, float]:
    """Clipping saturation of every v6 layer plus the pair-weight zero fraction.

    The pair weights round through an extra /127 the diff weights skip, so a
    large ``pair_zero`` fraction means the pair shift is still crushing the
    pair channel even when nothing clips at 127; the separate ``l1_diff_shift``
    protects the diff channel from the same step.
    """
    w1 = float(np.mean(np.abs(params["feature_weights"]) >= W1_LIMIT))
    l1_pairs = float(np.mean(np.abs(params["l1_weights"]) >= L1_LIMIT))
    l1_diff = float(np.mean(np.abs(params["l1_diff_weights"]) >= L1_LIMIT))
    w2 = float(np.mean(np.abs(params["output_weights"]) >= L1_LIMIT))
    pair_zero = float(np.mean(params["l1_weights"] == 0))
    return w1, l1_pairs, l1_diff, w2, pair_zero


def hidden_activations(params: dict, indices: np.ndarray, offsets: np.ndarray,
                       samples: np.ndarray, hidden_units: int) -> np.ndarray:
    """Hidden activations clipped to the CReLU range (int64, one row per sample)."""
    weight = np.asarray(params["feature_weights"], dtype=np.int64).reshape(
        INPUT_UNITS, hidden_units
    )
    return _sparse_hidden_crelu(
        weight, params["hidden_bias"], indices, offsets, samples, hidden_units
    )


def hidden_activations_v4_dual(
    params: dict, own_indices: np.ndarray, own_offsets: np.ndarray,
    opp_indices: np.ndarray, opp_offsets: np.ndarray,
    samples: np.ndarray, hidden_units: int
) -> tuple[np.ndarray, np.ndarray]:
    """Own and opponent CReLU activations for v4-dual (INPUT_UNITS = 9216)."""
    own = hidden_activations(params, own_indices, own_offsets, samples, hidden_units)
    opp = hidden_activations(params, opp_indices, opp_offsets, samples, hidden_units)
    return own, opp


def integer_scores(params: dict, hidden: np.ndarray, buckets: np.ndarray,
                   hidden_units: int) -> np.ndarray:
    half = hidden_units // 2
    pairs = hidden[:, :half] * hidden[:, half:]
    weight = params["output_weights"]
    bias = params["output_bias"]
    y = bias[buckets] + (pairs * weight[buckets]).sum(axis=1)
    return y >> int(params["output_shift"])


def integer_scores_v4_dual(params: dict, own: np.ndarray, opp: np.ndarray,
                           buckets: np.ndarray, hidden_units: int) -> np.ndarray:
    half = hidden_units // 2
    own_pairs = own[:, :half] * own[:, half:]
    opp_pairs = opp[:, :half] * opp[:, half:]
    both_pairs = np.concatenate([own_pairs, opp_pairs], axis=1)
    weight = params["output_weights"]
    bias = params["output_bias"]
    y = bias[buckets] + (both_pairs * weight[buckets]).sum(axis=1)
    return y >> int(params["output_shift"])


def saturation_fractions(params: dict, hidden_units: int) -> tuple[float, float]:
    weight = params["feature_weights"]
    output = params["output_weights"]
    return (
        float(np.mean(np.abs(weight) >= W1_LIMIT)),
        float(np.mean(np.abs(output) >= W2_LIMIT)),
    )


# ---------------------------------------------------------------------------
# Container writing
# ---------------------------------------------------------------------------


def nnue_payload_v4(params: dict, hidden_units: int) -> bytes:
    feature = params["feature_weights"].astype("<i2").reshape(-1).tobytes()
    hidden_bias = params["hidden_bias"].astype("<i4").reshape(-1).tobytes()
    output = params["output_weights"].astype("<i1").reshape(-1).tobytes()
    output_bias = params["output_bias"].astype("<i4").reshape(-1).tobytes()
    return feature + hidden_bias + output + output_bias


def nnue_container_v4(payload: bytes, hidden_units: int, hidden_shift: int,
                      output_shift: int, version: int = VERSION,
                      dual: bool = False) -> tuple[bytes, str]:
    """Halfka-only container (single-perspective layer3=0 or dual-perspective layer3=2)."""
    payload_hash = hashlib.sha256(payload).hexdigest()
    header = struct.pack(
        "<8sIIIIIBB2xHHQ",
        MAGIC,
        version,
        INPUT_UNITS,
        hidden_units,
        OUTPUT_BUCKETS,
        2 if dual else 0,
        hidden_shift,
        output_shift,
        len(QUANTIZATION),
        len(FEATURE_SET),
        len(payload),
    )
    container = (
        header
        + bytes.fromhex(payload_hash)
        + QUANTIZATION
        + FEATURE_SET
        + payload
    )
    return container, payload_hash


def nnue_payload_v5(params, hidden_units: int, l1_units: int) -> bytes:
    return (params["feature_weights"].astype("<i2").reshape(-1).tobytes() +
            params["hidden_bias"].astype("<i4").reshape(-1).tobytes() +
            params["l1_weights"].astype("<i1").reshape(-1).tobytes() +
            params["l1_bias"].astype("<i4").reshape(-1).tobytes() +
            params["output_weights"].astype("<i1").reshape(-1).tobytes() +
            params["output_bias"].astype("<i4").reshape(-1).tobytes())


def nnue_container_v5(payload, hidden_units: int, l1_units: int, hidden_shift: int,
                      output_shift: int, l1_shift: int):
    payload_hash = hashlib.sha256(payload).hexdigest()
    header = struct.pack("<8sIIIIIBBBBHHQ", MAGIC, V5_VERSION, V5_INPUT_UNITS,
                         hidden_units, OUTPUT_BUCKETS, l1_units, hidden_shift,
                         output_shift, l1_shift, 0, len(QUANTIZATION),
                         len(V5_FEATURE_SET), len(payload))
    container = header + bytes.fromhex(payload_hash) + QUANTIZATION + V5_FEATURE_SET + payload
    return container, payload_hash


def nnue_payload_v6(params, hidden_units: int, l1_units: int) -> bytes:
    """v6 payload: feature int16, hidden bias int32, pair int8, diff int8,
    L1 bias int32, output int8, output bias int32."""
    return (params["feature_weights"].astype("<i2").reshape(-1).tobytes() +
            params["hidden_bias"].astype("<i4").reshape(-1).tobytes() +
            params["l1_weights"].astype("<i1").reshape(-1).tobytes() +
            params["l1_diff_weights"].astype("<i1").reshape(-1).tobytes() +
            params["l1_bias"].astype("<i4").reshape(-1).tobytes() +
            params["output_weights"].astype("<i1").reshape(-1).tobytes() +
            params["output_bias"].astype("<i4").reshape(-1).tobytes())


def nnue_container_v6(payload, hidden_units: int, l1_units: int, hidden_shift: int,
                      output_shift: int, l1_shift: int, l1_diff_shift: int,
                      version: int = V6_VERSION):
    """Version 6 uses the v5 header with version = 6.

    The byte v5 reserves (header offset 31, after ``l1_shift``) carries
    ``l1_diff_shift``: the engine takes the legacy combined path when it is 0
    and the split pair/diff path when it is nonzero, so the trainer always
    writes ``sd >= 8`` there.
    """
    payload_hash = hashlib.sha256(payload).hexdigest()
    header = struct.pack("<8sIIIIIBBBBHHQ", MAGIC, version, V5_INPUT_UNITS,
                         hidden_units, OUTPUT_BUCKETS, l1_units, hidden_shift,
                         output_shift, l1_shift, l1_diff_shift, len(QUANTIZATION),
                         len(V5_FEATURE_SET), len(payload))
    container = header + bytes.fromhex(payload_hash) + QUANTIZATION + V5_FEATURE_SET + payload
    return container, payload_hash


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=pathlib.Path, default=None,
                        help="koi-dataset-v1 binary dataset (preferred)")
    parser.add_argument("--corpus", type=pathlib.Path, default=None,
                        help="text FEN;cp;best_move corpus")
    parser.add_argument("--net-out", type=pathlib.Path,
                        default=pathlib.Path("artifacts/training/koi-v4.nnue"))
    parser.add_argument("--meta-out", type=pathlib.Path,
                        default=pathlib.Path("artifacts/training/koi-v4.metadata.json"))
    parser.add_argument("--rows", type=int, default=0, help="0 = all available rows")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="stop when val_mae_cp does not improve for N epochs (0 = off)")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--hidden-units", type=int, default=1024)
    parser.add_argument("--hidden-shifts", type=int, nargs="+", default=[6, 7, 8])
    parser.add_argument("--output-shifts", type=int, nargs="+", default=[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
    parser.add_argument("--tune-samples", type=int, default=4000)
    parser.add_argument("--float-out", type=pathlib.Path, default=None,
                        help="optional path for a float checkpoint after training")
    parser.add_argument("--float-in", type=pathlib.Path, default=None,
                        help="load a float checkpoint and skip training (quantize only)")
    parser.add_argument("--init-nnue", type=pathlib.Path, nargs="+", default=None,
                        help="warm-start from one or more existing v4/v4-dual .nnue files (weight soup)")
    parser.add_argument("--dual-opp-scale", type=float, default=0.25,
                        help="initial opponent head fraction when warm-starting v4-dual from v4")
    parser.add_argument("--loss", choices=["smooth-l1", "wdl-sigmoid"], default="smooth-l1",
                        help="training loss function (default: smooth-l1)")
    parser.add_argument("--wdl-scale", type=float, default=400.0,
                        help="WDL sigmoid centipawn scaling factor (default: 400.0)")
    parser.add_argument("--wdl-power", type=float, default=2.5,
                        help="WDL sigmoid loss power exponent (default: 2.5)")
    parser.add_argument("--output-scales", type=float, nargs="+", default=[1.0],
                        help="output scale multipliers searched during quantization")
    parser.add_argument("--feature-lr-scale", type=float, default=1.0,
                        help="learning rate multiplier for the feature transformer when warm-starting")
    parser.add_argument("--arch", choices=["v4", "v4-dual", "v5", "v6", "v8"], default="v5",
                        help="network architecture to train (default: v5)")
    parser.add_argument("--l1-units", type=int, default=V5_L1_UNITS,
                        help="v5/v6 hidden L1 width (8..128)")
    parser.add_argument("--l1-shifts", type=int, nargs="+", default=[6, 7, 8],
                        help="v5/v6 quantized L1 shift candidates")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto",
                        help="training device override (default: auto / KOI_NNUE_DEVICE)")
    parser.add_argument("--amp", action="store_true",
                        help="use bfloat16 autocast during forward pass on MPS/CUDA (fp32 master weights)")
    parser.add_argument("--device-cache-mb", type=int, default=1536,
                        help="max MiB of compact int32 features staged on MPS/CUDA memory (0 = stream)")
    parser.add_argument("--workers", type=int, default=1,
                        help="worker processes for text corpus encoding (default: 1)")
    return parser


def resolve_training_device(requested: str | None = None) -> "torch.device":
    """Select the training device; CLI ``--device`` or ``KOI_NNUE_DEVICE`` overrides."""
    if requested is not None and requested.strip().lower() not in ("", "auto"):
        preference = requested.strip().lower()
    else:
        preference = os.environ.get("KOI_NNUE_DEVICE", "auto").strip().lower()
        if preference == "":
            preference = "auto"
    if preference not in ("auto", "cpu", "cuda", "mps"):
        raise TrainerError(
            f"unsupported KOI_NNUE_DEVICE={preference!r}; expected auto, cpu, cuda, or mps"
        )
    if preference == "cuda" and not torch.cuda.is_available():
        raise TrainerError("KOI_NNUE_DEVICE=cuda was set but CUDA is not available")
    if preference == "mps" and not _mps_available():
        raise TrainerError("KOI_NNUE_DEVICE=mps was set but MPS is not available")
    if preference == "cpu":
        return torch.device("cpu")
    if preference in ("cuda", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    if preference in ("mps", "auto") and _mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def prepare_dual_training(args, *, check_l1: bool = False) -> tuple["torch.device", int, int]:
    """Validate common trainer CLI flags, configure threads, and select the device."""
    if torch is None:  # pragma: no cover - environment dependent
        raise TrainerError("PyTorch is required for training; install torch")
    if not args.dataset and not args.corpus:
        raise TrainerError("either --dataset or --corpus is required")
    torch.set_num_threads(max(1, args.threads))
    device = resolve_training_device(getattr(args, "device", None))
    log(_describe_device(device))
    hidden_units = args.hidden_units
    if hidden_units < 32 or hidden_units % 2 != 0:
        raise TrainerError("hidden units must be even and at least 32")
    l1_units = args.l1_units
    if check_l1 and (l1_units < 8 or l1_units > 128):
        raise TrainerError("L1 units must be between 8 and 128")
    return device, hidden_units, l1_units


def split_train_val(rows: int, val_fraction: float, rng, scores: np.ndarray, *,
                    target_dtype=np.float32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle row indices, split out validation rows, and scale CP targets."""
    if not math.isfinite(val_fraction) or not (0.0 < val_fraction < 1.0):
        raise TrainerError("--val-fraction must be finite and strictly between 0 and 1")
    if rows < 2:
        raise TrainerError("at least 2 usable rows are required to split train and validation sets")
    order = rng.permutation(rows)
    val_count = min(rows - 1, max(1, int(rows * val_fraction)))
    return order[:val_count], order[val_count:], scores.astype(target_dtype) / TARGET_SCALE


def build_feature_head_param_groups(model: "nn.Module", learning_rate: float,
                                    feature_lr_scale: float) -> list[dict]:
    """Apply separate learning-rate scaling to the feature transformer vs head."""
    return [
        {"params": [model.feature.weight, model.hidden_bias],
         "lr": learning_rate * feature_lr_scale},
        {"params": [model.output_weight, model.output_bias],
         "lr": learning_rate},
    ]


def _atomic_write_bytes(path: pathlib.Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            handle.write(payload)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def write_nnue_artifact(net_out: pathlib.Path | str, meta_out: pathlib.Path | str,
                        container: bytes, metadata: dict) -> None:
    """Write the quantized container and its JSON metadata sidecar cleanly."""
    net_path = pathlib.Path(net_out)
    meta_path = pathlib.Path(meta_out)
    if net_path.exists() and not net_path.is_file():
        raise TrainerError(f"--net-out is not a regular file: {net_path}")
    if meta_path.exists() and not meta_path.is_file():
        raise TrainerError(f"--meta-out is not a regular file: {meta_path}")
    if _same_path(net_path, meta_path):
        raise TrainerError(f"--net-out and --meta-out must differ: {net_path}")
    try:
        _atomic_write_bytes(net_path, container)
        _atomic_write_bytes(
            meta_path, (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
        )
    except OSError as exc:
        raise TrainerError(f"failed to write NNUE artifact: {exc}") from exc
    log(f"wrote {net_path} ({len(container)} bytes) and {meta_path}")


class BestCheckpointTracker:
    """Tracks the lowest-MAE validation checkpoint and early-stop patience."""

    def __init__(self) -> None:
        self.best_state: dict[str, "torch.Tensor"] | None = None
        self.best_epoch = 0
        self.best_val_mae = float("inf")
        self.epochs_without_improvement = 0

    def observe(self, epoch: int, val_mae: float, model: "nn.Module",
                patience: int) -> bool:
        if val_mae < self.best_val_mae:
            self.best_val_mae = val_mae
            self.best_epoch = epoch
            self.best_state = {name: value.detach().cpu().clone()
                               for name, value in model.state_dict().items()}
            self.epochs_without_improvement = 0
            log(f"best val epoch {epoch} mae {val_mae:.2f}")
            return False
        self.epochs_without_improvement += 1
        if patience > 0 and self.epochs_without_improvement >= patience:
            log(f"early stop at epoch {epoch} (best epoch {self.best_epoch})")
            return True
        return False

    def finalize(self, model: "nn.Module", device: "torch.device",
                 float_out: pathlib.Path | None, *,
                 empty_cuda_cache: bool = False,
                 saved_prefix: str = "saved float checkpoint to") -> None:
        _sync_device(device)
        model.to("cpu")
        if empty_cuda_cache:
            _empty_device_cache(device)
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
            log(f"exporting best-val checkpoint (epoch {self.best_epoch}, "
                f"mae {self.best_val_mae:.2f})")
        if float_out is not None:
            float_path = pathlib.Path(float_out)
            if float_path.exists() and not float_path.is_file():
                raise TrainerError(f"--float-out is not a regular file: {float_path}")
            try:
                float_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), float_path)
            except OSError as exc:
                raise TrainerError(f"failed to save float checkpoint {float_path}: {exc}") from exc
            log(f"{saved_prefix} {float_out}")


def _load_dual_training_corpus(
    args,
    binary_loader,
    text_loader,
    *,
    range_label: str | None = None,
    limit: int | None = None,
    prepack: bool = False,
    pad_idx: int = INPUT_UNITS,
):
    started = time.perf_counter()
    row_limit = args.rows if limit is None else limit
    if args.dataset:
        (own_indices, own_offsets, opp_indices, opp_offsets, scores,
         buckets) = binary_loader(pathlib.Path(args.dataset), row_limit)
    else:
        workers = int(getattr(args, "workers", 1))
        if "workers" in inspect.signature(text_loader).parameters:
            (own_indices, own_offsets, opp_indices, opp_offsets, scores,
             buckets) = text_loader(pathlib.Path(args.corpus), row_limit, workers=workers)
        else:
            (own_indices, own_offsets, opp_indices, opp_offsets, scores,
             buckets) = text_loader(pathlib.Path(args.corpus), row_limit)
    rows = own_offsets.size - 1
    if rows <= 0:
        raise TrainerError("no training rows were loaded")
    buckets = np.asarray(buckets, dtype=np.int64)
    if range_label is not None and (
        buckets.size != rows or int(buckets.min()) < 0 or int(buckets.max()) >= OUTPUT_BUCKETS
    ):
        raise TrainerError(f"piece-count buckets are outside the {range_label} head range")
    own_active = int(np.max(own_offsets[1:] - own_offsets[:-1]))
    opp_active = int(np.max(opp_offsets[1:] - opp_offsets[:-1]))
    pad_length = max(own_active, opp_active, 1)
    prepacked_dual = None
    if prepack:
        all_own_flat = _prepack_padded_idx(own_indices, own_offsets, pad_length, pad_idx)
        all_opp_flat = _prepack_padded_idx(opp_indices, opp_offsets, pad_length, pad_idx)
        prepacked_dual = (all_own_flat, all_opp_flat)
    log(f"loaded {rows} rows ({own_active} own, {opp_active} opp, pad {pad_length}) "
        f"in {time.perf_counter() - started:.2f}s")
    return (
        own_indices,
        own_offsets,
        opp_indices,
        opp_offsets,
        scores,
        buckets,
        rows,
        pad_length,
        prepacked_dual,
    )


def _train_dual_smooth_l1(
    model,
    own_indices,
    own_offsets,
    opp_indices,
    opp_offsets,
    scores,
    buckets,
    targets,
    train_order,
    val_order,
    pad_length: int,
    args,
    device,
    prepacked_dual=None,
) -> tuple[BestCheckpointTracker, int]:
    if args.float_in:
        model.load_state_dict(torch.load(args.float_in, map_location="cpu"))
        log(f"loaded float checkpoint from {args.float_in}")
    model.to(device)
    epochs = 0 if args.float_in else max(1, args.epochs)
    optimizer = _build_adamw(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, device=device
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loss_fn = torch.nn.SmoothL1Loss(reduction="sum")
    use_amp = bool(getattr(args, "amp", False))
    cache_mb = int(getattr(args, "device_cache_mb", 1536))
    batcher = (
        TensorBatcher(
            own_flat=prepacked_dual[0],
            opp_flat=prepacked_dual[1],
            buckets=buckets,
            targets=targets,
            device=device,
            device_cache_mb=cache_mb,
        )
        if prepacked_dual is not None and len(prepacked_dual) == 2
        else None
    )
    tracker = BestCheckpointTracker()
    epochs_run = 0
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        loss_acc = torch.zeros((), dtype=torch.float32, device=device)
        seen = 0
        iterator = (
            batcher.iter_dual(train_order, args.batch_size)
            if batcher is not None and batcher.resident
            else batches_dual(
                own_indices, own_offsets, opp_indices, opp_offsets, buckets, targets,
                train_order, args.batch_size, pad_length, prepacked_dual=prepacked_dual)
        )
        is_resident = batcher is not None and batcher.resident
        for (own_flat, own_weights, opp_flat, opp_weights, batch_buckets,
             batch_targets) in iterator:
            if not is_resident:
                own_flat = own_flat.to(device)
                if own_weights is not None:
                    own_weights = own_weights.to(device)
                opp_flat = opp_flat.to(device)
                if opp_weights is not None:
                    opp_weights = opp_weights.to(device)
                batch_buckets = batch_buckets.to(device)
                batch_targets = batch_targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, use_amp):
                prediction = model(own_flat, own_weights, opp_flat, opp_weights, batch_buckets)
            loss = loss_fn(prediction.float(), batch_targets)
            loss.backward()
            optimizer.step()
            loss_acc = loss_acc + loss.detach().to(torch.float32)
            seen += int(own_flat.shape[0])
        scheduler.step()
        epochs_run = epoch
        train_loss = float(loss_acc.item()) / max(1, seen)
        val_prediction = validate_v5(model, own_indices, own_offsets, opp_indices,
                                     opp_offsets, buckets, targets, val_order,
                                     args.batch_size, pad_length, device,
                                     prepacked_dual=prepacked_dual, batcher=batcher)
        val_loss = float(np.mean(np.abs(val_prediction / TARGET_SCALE - targets[val_order])))
        val_mae = float(np.mean(np.abs(val_prediction - scores[val_order])))
        elapsed = time.perf_counter() - epoch_started
        pos_s = int(seen / max(elapsed, 1e-6))
        log(f"epoch {epoch}/{epochs} train_loss {train_loss:.5f} val_loss {val_loss:.5f} "
            f"val_mae_cp {val_mae:.2f} time {elapsed:.1f}s pos_s {pos_s}")
        if tracker.observe(epoch, val_mae, model, args.early_stop_patience):
            break
    tracker.finalize(model, device, args.float_out, empty_cuda_cache=True)
    return tracker, epochs_run


def _select_v5_quantization(
    model,
    own_indices,
    own_offsets,
    opp_indices,
    opp_offsets,
    scores,
    buckets,
    tune_order,
    hidden_units: int,
    args,
):
    feature_f = model.feature.weight.detach().cpu().numpy().astype(np.float64)
    hidden_bias_f = model.hidden_bias.detach().cpu().numpy().astype(np.float64)
    l1_weight_f = model.l1_weight.detach().cpu().numpy().astype(np.float64)
    l1_bias_f = model.l1_bias.detach().cpu().numpy().astype(np.float64)
    output_weight = model.output_weight.detach().cpu().numpy().astype(np.float64)
    output_bias = model.output_bias.detach().cpu().numpy().astype(np.float64)
    tune_buckets = buckets[tune_order]
    tune_scores = scores[tune_order]
    best = None
    best_output_saturated = False
    best_hidden_saturated = False
    for hidden_shift in args.hidden_shifts:
        scale = float(2**hidden_shift)
        feature_q = np.clip(np.rint(feature_f * scale), -W1_LIMIT, W1_LIMIT).astype(np.int64)
        hidden_bias_q = np.rint(hidden_bias_f * scale).astype(np.int64)
        w1_sat = float(np.mean(np.abs(feature_q) >= W1_LIMIT))
        feat_params = {"feature_weights": feature_q, "hidden_bias": hidden_bias_q}
        own_hidden, opp_hidden = hidden_activations_dual(
            feat_params, own_indices, own_offsets, opp_indices, opp_offsets, tune_order,
            hidden_units)
        pairs = own_hidden * opp_hidden
        for l1_shift in args.l1_shifts:
            l1_scale = float(2**l1_shift)
            l1_weight_q = np.clip(
                np.rint(l1_weight_f * l1_scale / 127.0), -L1_LIMIT, L1_LIMIT
            ).astype(np.int64)
            l1_bias_q = np.rint(l1_bias_f * 127.0 * l1_scale).astype(np.int64)
            l1_sat = float(np.mean(np.abs(l1_weight_q) >= L1_LIMIT))
            l1_act = np.clip((pairs @ l1_weight_q.T + l1_bias_q) >> l1_shift, 0, 127)
            for output_shift in args.output_shifts:
                out_w_q = np.clip(
                    np.rint(output_weight * TARGET_SCALE * float(2**output_shift) / 127.0),
                    -L1_LIMIT, L1_LIMIT).astype(np.int64)
                out_b_q = np.rint(
                    output_bias * TARGET_SCALE * float(2**output_shift)).astype(np.int64)
                candidate = (out_b_q[tune_buckets] + (l1_act * out_w_q[tune_buckets]).sum(axis=1)) >> output_shift
                mae = float(np.mean(np.abs(candidate - tune_scores)))
                # An output layer that clips silently destroys the evaluator, so
                # any candidate without output saturation beats one with it.
                # Hidden/L1 clipping is only harmful in bulk, so small amounts
                # (<= 5%) are tolerated instead of discarding a good candidate.
                w2_sat = float(np.mean(np.abs(out_w_q) >= L1_LIMIT))
                output_saturated = w2_sat > 0.0
                hidden_saturated = max(w1_sat, l1_sat) > 0.05
                log(f"quantization v5 s1={hidden_shift} s_l1={l1_shift} k3={output_shift} "
                    f"val_mae_cp {mae:.2f} saturation {w1_sat:.4f},{l1_sat:.4f},{w2_sat:.4f}")
                if best is None or ((output_saturated, hidden_saturated, mae)
                                    < (best_output_saturated, best_hidden_saturated, best[0])):
                    best = (mae, hidden_shift, l1_shift, output_shift, {
                        "feature_weights": feature_q,
                        "hidden_bias": hidden_bias_q,
                        "l1_weights": l1_weight_q,
                        "l1_bias": l1_bias_q,
                        "output_weights": out_w_q,
                        "output_bias": out_b_q,
                        "hidden_shift": hidden_shift,
                        "l1_shift": l1_shift,
                        "output_shift": output_shift,
                    })
                    best_output_saturated = output_saturated
                    best_hidden_saturated = hidden_saturated
    if best is None:
        raise TrainerError("no quantization candidate was evaluated")
    return best


def _select_v6_quantization(
    model,
    own_indices,
    own_offsets,
    opp_indices,
    opp_offsets,
    scores,
    buckets,
    tune_order,
    hidden_units: int,
    args,
):
    feature_f = model.feature.weight.detach().cpu().numpy().astype(np.float64)
    hidden_bias_f = model.hidden_bias.detach().cpu().numpy().astype(np.float64)
    l1_weight_f = model.l1_weight.detach().cpu().numpy().astype(np.float64)
    l1_diff_weight_f = model.l1_diff_weight.detach().cpu().numpy().astype(np.float64)
    l1_bias_f = model.l1_bias.detach().cpu().numpy().astype(np.float64)
    output_weight = model.output_weight.detach().cpu().numpy().astype(np.float64)
    output_bias = model.output_bias.detach().cpu().numpy().astype(np.float64)
    tune_buckets = buckets[tune_order]
    tune_scores = scores[tune_order]
    best = None
    best_output_saturated = False
    best_hidden_saturated = False
    best_pair_zero_high = False
    # v6 only works with hidden shift 7: shift 6 compresses the whole pipeline
    # ~2x and shift 8 clips the hidden CReLU at 127.
    if list(args.hidden_shifts) != [7]:
        log("hidden shift pinned to 7 for v6 (only self-consistent value)")
    # Precompute output-layer candidates once (independent of hidden/L1 shifts).
    output_candidates = []
    for output_shift in range(4, 9):
        out_w_q = np.clip(
            np.rint(output_weight * TARGET_SCALE * float(2**output_shift) / 127.0),
            -L1_LIMIT, L1_LIMIT).astype(np.int64)
        out_b_q = np.rint(
            output_bias * TARGET_SCALE * float(2**output_shift)).astype(np.int64)
        w2_sat = float(np.mean(np.abs(out_w_q) >= L1_LIMIT))
        output_candidates.append((output_shift, out_w_q, out_b_q, out_w_q[tune_buckets], out_b_q[tune_buckets], w2_sat))
    l1_bias_q = np.rint(l1_bias_f * 127.0).astype(np.int64)
    # The pair and diff channels have independent integer scales, so the export
    # searches their shifts separately: the pair weights need sp >= 8 to stop
    # rounding to zero in bulk, while the diff weights are already 127x finer
    # and need only sd = 8..10.  k3 keeps the historical 4..8 range.
    for hidden_shift in [7]:
        scale = float(2**hidden_shift)
        feature_q = np.clip(np.rint(feature_f * scale), -W1_LIMIT, W1_LIMIT).astype(np.int64)
        hidden_bias_q = np.rint(hidden_bias_f * scale).astype(np.int64)
        w1_sat = float(np.mean(np.abs(feature_q) >= W1_LIMIT))
        feat_params = {"feature_weights": feature_q, "hidden_bias": hidden_bias_q}
        own_hidden, opp_hidden = hidden_activations_dual(
            feat_params, own_indices, own_offsets, opp_indices, opp_offsets,
            tune_order, hidden_units)
        pairs = own_hidden * opp_hidden
        diff = own_hidden - opp_hidden
        diff_cache = {}
        for l1_diff_shift in range(8, 11):
            diff_w_q = np.clip(
                np.rint(l1_diff_weight_f * float(2**l1_diff_shift)), -L1_LIMIT, L1_LIMIT
            ).astype(np.int64)
            diff_term = (diff @ diff_w_q.T) >> l1_diff_shift
            l1_diff_sat = float(np.mean(np.abs(diff_w_q) >= L1_LIMIT))
            diff_cache[l1_diff_shift] = (diff_w_q, diff_term, l1_diff_sat)
        for l1_shift in range(8, 15):
            pair_w_q = np.clip(
                np.rint(l1_weight_f * float(2**l1_shift) / 127.0), -L1_LIMIT, L1_LIMIT
            ).astype(np.int64)
            pair_term = (pairs @ pair_w_q.T) >> l1_shift
            l1_pair_sat = float(np.mean(np.abs(pair_w_q) >= L1_LIMIT))
            pair_zero_sat = float(np.mean(pair_w_q == 0))
            for l1_diff_shift in range(8, 11):
                diff_w_q, diff_term, l1_diff_sat = diff_cache[l1_diff_shift]
                l1_act = np.clip(pair_term + diff_term + l1_bias_q, 0, 127)
                l1_sat = float(np.mean((l1_act == 0) | (l1_act == 127)))
                hidden_saturated = max(w1_sat, l1_pair_sat, l1_diff_sat) > 0.05
                pair_zero_high = pair_zero_sat > 0.10
                for output_shift, out_w_q, out_b_q, out_w_b, out_b_b, w2_sat in output_candidates:
                    candidate = (out_b_b + (l1_act * out_w_b).sum(axis=1)) >> output_shift
                    mae = float(np.mean(np.abs(candidate - tune_scores)))
                    output_saturated = w2_sat > 0.0
                    log(f"quantization v6 s1={hidden_shift} sp={l1_shift} "
                        f"sd={l1_diff_shift} k3={output_shift} val_mae_cp {mae:.2f} "
                        f"saturation {w1_sat:.4f},{l1_pair_sat:.4f},"
                        f"{l1_diff_sat:.4f},{w2_sat:.4f} pair_zero "
                        f"{pair_zero_sat:.4f} l1_sat {l1_sat:.4f}")
                    if best is None or (
                            (output_saturated, hidden_saturated, pair_zero_high, mae)
                            < (best_output_saturated, best_hidden_saturated,
                               best_pair_zero_high, best[0])):
                        best = (mae, hidden_shift, l1_shift, l1_diff_shift, output_shift, {
                            "feature_weights": feature_q,
                            "hidden_bias": hidden_bias_q,
                            "l1_weights": pair_w_q,
                            "l1_diff_weights": diff_w_q,
                            "l1_bias": l1_bias_q,
                            "output_weights": out_w_q,
                            "output_bias": out_b_q,
                            "hidden_shift": hidden_shift,
                            "l1_shift": l1_shift,
                            "l1_diff_shift": l1_diff_shift,
                            "output_shift": output_shift,
                        })
                        best_output_saturated = output_saturated
                        best_hidden_saturated = hidden_saturated
                        best_pair_zero_high = pair_zero_high
    if best is None:
        raise TrainerError("no quantization candidate was evaluated")
    return best


def _select_v4_dual_quantization(
    model,
    own_indices,
    own_offsets,
    opp_indices,
    opp_offsets,
    scores,
    buckets,
    tune_order,
    hidden_units: int,
    args,
):
    best = None
    output_weight = model.output_weight.detach().cpu().numpy().astype(np.float64)
    output_bias = model.output_bias.detach().cpu().numpy().astype(np.float64)
    tune_buckets = buckets[tune_order]
    tune_scores = scores[tune_order]
    half = hidden_units // 2
    for hidden_shift in args.hidden_shifts:
        params = quantize_v4(model, hidden_shift, 0)
        w1_sat = float(np.mean(np.abs(params["feature_weights"]) >= W1_LIMIT))
        own_hidden, opp_hidden = hidden_activations_v4_dual(
            params, own_indices, own_offsets, opp_indices, opp_offsets,
            tune_order, hidden_units
        )
        both_pairs = np.concatenate(
            [own_hidden[:, :half] * own_hidden[:, half:],
             opp_hidden[:, :half] * opp_hidden[:, half:]],
            axis=1,
        )
        inv_scale_sq = 1.0 / (2.0 ** (2 * hidden_shift))
        for output_shift in args.output_shifts:
            shift_mult = 2.0**output_shift
            for out_scale in args.output_scales:
                eff_scale = TARGET_SCALE * float(out_scale) * shift_mult
                out_w_q = np.clip(
                    np.rint(output_weight * eff_scale * inv_scale_sq),
                    -W2_LIMIT, W2_LIMIT
                ).astype(np.int64)
                out_b_q = np.rint(output_bias * eff_scale).astype(np.int64)
                candidate = (out_b_q[tune_buckets] + (both_pairs * out_w_q[tune_buckets]).sum(axis=1)) >> output_shift
                mae = float(np.mean(np.abs(candidate - tune_scores)))
                w2_sat = float(np.mean(np.abs(out_w_q) >= W2_LIMIT))
                output_saturated = w2_sat > 0.0
                log(f"quantization v4-dual s1={hidden_shift} k3={output_shift} "
                    f"scale={out_scale:.2f} val_mae_cp {mae:.2f} sat {w1_sat:.4f},{w2_sat:.4f}")
                key_tuple = (output_saturated, mae)
                if best is None or key_tuple < best[0]:
                    best = (key_tuple, mae, hidden_shift, output_shift, out_scale, {
                        "feature_weights": params["feature_weights"],
                        "hidden_bias": params["hidden_bias"],
                        "output_weights": out_w_q,
                        "output_bias": out_b_q,
                        "hidden_shift": hidden_shift,
                        "output_shift": output_shift,
                    })
    assert best is not None
    return best[1:]


def main_v5(args, rng) -> int:
    """Train, quantize, and export a v5 network (threats + dual-perspective head)."""
    device, hidden_units, l1_units = prepare_dual_training(args, check_l1=True)
    (own_indices, own_offsets, opp_indices, opp_offsets, scores, buckets,
     rows, pad_length, prepacked_dual) = _load_dual_training_corpus(
        args, load_binary_dataset_v2, load_text_corpus_v5,
        range_label="v5", prepack=True, pad_idx=V5_INPUT_UNITS,
    )
    val_order, train_order, targets = split_train_val(rows, args.val_fraction, rng, scores)
    model = KoiNetV5(hidden_units, l1_units)
    _train_dual_smooth_l1(
        model, own_indices, own_offsets, opp_indices, opp_offsets, scores,
        buckets, targets, train_order, val_order, pad_length, args, device,
        prepacked_dual=prepacked_dual,
    )

    tune_order = val_order
    if args.tune_samples and args.tune_samples < tune_order.size:
        tune_order = rng.choice(tune_order, size=args.tune_samples, replace=False)
    best_mae, best_hidden_shift, best_l1_shift, best_output_shift, best_params = (
        _select_v5_quantization(
            model, own_indices, own_offsets, opp_indices, opp_offsets, scores,
            buckets, tune_order, hidden_units, args,
        )
    )
    log(f"selected v5 s1={best_hidden_shift} s_l1={best_l1_shift} k3={best_output_shift} "
        f"val_mae_cp {best_mae:.2f}")

    float_prediction = validate_v5(model, own_indices, own_offsets, opp_indices, opp_offsets,
                                   buckets, targets, val_order, args.batch_size, pad_length,
                                   prepacked_dual=prepacked_dual)
    float_mae = float(np.mean(np.abs(float_prediction - scores[val_order])))
    w1_saturation, l1_saturation, w2_saturation = saturation_fractions_v5(best_params)
    payload = nnue_payload_v5(best_params, hidden_units, l1_units)
    container, payload_hash = nnue_container_v5(payload, hidden_units, l1_units,
                                                best_hidden_shift, best_output_shift,
                                                best_l1_shift)
    net_out = args.net_out
    meta_out = args.meta_out
    if pathlib.Path(net_out).name == "koi-v4.nnue":
        net_out = str(pathlib.Path(net_out).with_name("koi-v5.nnue"))
    if pathlib.Path(meta_out).name == "koi-v4.metadata.json":
        meta_out = str(pathlib.Path(meta_out).with_name("koi-v5.metadata.json"))
    metadata = {
        "schema": "koi-nnue-training-metadata-v3",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus": str(args.dataset or args.corpus),
        "rows_used": int(rows),
        "val_rows": int(val_order.size),
        "feature_set": V5_FEATURE_SET.decode(),
        "quantization": QUANTIZATION.decode(),
        "architecture": {
            "input": V5_INPUT_UNITS,
            "hidden": hidden_units,
            "l1": l1_units,
            "output_buckets": OUTPUT_BUCKETS,
            "groups": [FEATURE_SET.decode(), THREAT_FEATURE_SET.decode()],
        },
        "activation": "crelu-pair-l1",
        "hidden_shift": best_hidden_shift,
        "l1_shift": best_l1_shift,
        "output_shift": best_output_shift,
        "epochs": max(1, args.epochs),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "target_scale": TARGET_SCALE,
        "val_mae_cp": float_mae,
        "val_round_trip_mae_cp": best_mae,
        "w1_saturation": w1_saturation,
        "l1_saturation": l1_saturation,
        "w2_saturation": w2_saturation,
        "payload_sha256": payload_hash,
        "network_sha256": hashlib.sha256(container).hexdigest(),
        "command": " ".join(sys.argv),
    }
    write_nnue_artifact(net_out, meta_out, container, metadata)
    return 0


def main_v6(args, rng, *, format_version: int = V6_VERSION,
            arch_label: str = "v6") -> int:
    """Train, quantize, and export a v6 network (v5 head plus the diff channel)."""
    device, hidden_units, l1_units = prepare_dual_training(args, check_l1=True)
    (own_indices, own_offsets, opp_indices, opp_offsets, scores, buckets,
     rows, pad_length, prepacked_dual) = _load_dual_training_corpus(
        args, load_binary_dataset_v2, load_text_corpus_v5,
        range_label="v6", prepack=True, pad_idx=V5_INPUT_UNITS,
    )
    val_order, train_order, targets = split_train_val(rows, args.val_fraction, rng, scores)
    model = KoiNetV6(hidden_units, l1_units)
    tracker, epochs_run = _train_dual_smooth_l1(
        model, own_indices, own_offsets, opp_indices, opp_offsets, scores,
        buckets, targets, train_order, val_order, pad_length, args, device,
        prepacked_dual=prepacked_dual,
    )

    tune_order = val_order
    if args.tune_samples and args.tune_samples < tune_order.size:
        tune_order = rng.choice(tune_order, size=args.tune_samples, replace=False)
    (best_mae, best_hidden_shift, best_l1_shift, best_l1_diff_shift,
     best_output_shift, best_params) = _select_v6_quantization(
        model, own_indices, own_offsets, opp_indices, opp_offsets, scores,
        buckets, tune_order, hidden_units, args,
    )
    log(f"selected v6 s1={best_hidden_shift} sp={best_l1_shift} "
        f"sd={best_l1_diff_shift} k3={best_output_shift} val_mae_cp {best_mae:.2f}")

    float_prediction = validate_v5(model, own_indices, own_offsets, opp_indices, opp_offsets,
                                   buckets, targets, val_order, args.batch_size, pad_length,
                                   prepacked_dual=prepacked_dual)
    float_mae = float(np.mean(np.abs(float_prediction - scores[val_order])))
    (w1_saturation, l1_saturation, l1_diff_saturation, w2_saturation,
     pair_zero_saturation) = saturation_fractions_v6(best_params)
    payload = nnue_payload_v6(best_params, hidden_units, l1_units)
    container, payload_hash = nnue_container_v6(payload, hidden_units, l1_units,
                                                best_hidden_shift, best_output_shift,
                                                best_l1_shift, best_l1_diff_shift,
                                                version=format_version)
    net_out = args.net_out
    meta_out = args.meta_out
    if pathlib.Path(net_out).name in ("koi-v4.nnue", "koi-v5.nnue"):
        net_out = str(pathlib.Path(net_out).with_name("koi-v6.nnue"))
    if pathlib.Path(meta_out).name in ("koi-v4.metadata.json", "koi-v5.metadata.json"):
        meta_out = str(pathlib.Path(meta_out).with_name("koi-v6.metadata.json"))
    metadata = {
        "schema": "koi-nnue-training-metadata-v3",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus": str(args.dataset or args.corpus),
        "rows_used": int(rows),
        "val_rows": int(val_order.size),
        "feature_set": V5_FEATURE_SET.decode(),
        "quantization": QUANTIZATION.decode(),
        "arch": arch_label,
        "format_version": format_version,
        "architecture": {
            "input": V5_INPUT_UNITS,
            "hidden": hidden_units,
            "l1": l1_units,
            "output_buckets": OUTPUT_BUCKETS,
            "groups": [FEATURE_SET.decode(), THREAT_FEATURE_SET.decode()],
        },
        "activation": "crelu-pair-diff-l1",
        "hidden_shift": best_hidden_shift,
        "l1_shift": best_l1_shift,
        "l1_diff_shift": best_l1_diff_shift,
        "output_shift": best_output_shift,
        "epochs": max(1, args.epochs),
        "best_epoch": tracker.best_epoch,
        "epochs_run": epochs_run,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "target_scale": TARGET_SCALE,
        "val_mae_cp": float_mae,
        "val_round_trip_mae_cp": best_mae,
        "w1_saturation": w1_saturation,
        "l1_saturation": l1_saturation,
        "l1_diff_saturation": l1_diff_saturation,
        "w2_saturation": w2_saturation,
        "l1_pair_zero_fraction": pair_zero_saturation,
        "payload_sha256": payload_hash,
        "network_sha256": hashlib.sha256(container).hexdigest(),
        "command": " ".join(sys.argv),
    }
    write_nnue_artifact(net_out, meta_out, container, metadata)
    return 0


def _train_v4_dual_model(
    model,
    own_indices,
    own_offsets,
    opp_indices,
    opp_offsets,
    buckets,
    scores,
    targets,
    train_order,
    val_order,
    pad_length: int,
    prepacked_dual,
    args,
    device,
    rng,
) -> int:
    if args.float_in is not None:
        model.load_state_dict(torch.load(args.float_in, map_location="cpu"))
        log(f"loaded float checkpoint from {args.float_in}")
    model.to(device)
    epochs = 0 if args.float_in is not None else max(0, args.epochs)
    param_groups = build_feature_head_param_groups(
        model, args.learning_rate, args.feature_lr_scale
    )
    optimizer = _build_adamw(
        param_groups, lr=args.learning_rate, weight_decay=args.weight_decay, device=device
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    smooth_l1_fn = torch.nn.SmoothL1Loss()
    use_amp = bool(getattr(args, "amp", False))
    cache_mb = int(getattr(args, "device_cache_mb", 1536))
    batcher = (
        TensorBatcher(
            own_flat=prepacked_dual[0],
            opp_flat=prepacked_dual[1],
            buckets=buckets,
            targets=targets,
            device=device,
            device_cache_mb=cache_mb,
        )
        if prepacked_dual is not None and len(prepacked_dual) == 2
        else None
    )
    tracker = BestCheckpointTracker()
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        loss_acc = torch.zeros((), dtype=torch.float32, device=device)
        seen = 0
        permutation = rng.permutation(train_order)
        is_resident = batcher is not None and batcher.resident
        iterator = (
            batcher.iter_dual(permutation, args.batch_size)
            if is_resident
            else batches_dual(
                own_indices, own_offsets, opp_indices, opp_offsets, buckets, targets,
                permutation, args.batch_size, pad_length, prepacked_dual=prepacked_dual)
        )
        for (own_flat, own_weights, opp_flat, opp_weights, batch_buckets,
             batch_targets) in iterator:
            if not is_resident:
                own_flat = own_flat.to(device)
                if own_weights is not None:
                    own_weights = own_weights.to(device)
                opp_flat = opp_flat.to(device)
                if opp_weights is not None:
                    opp_weights = opp_weights.to(device)
                batch_buckets = batch_buckets.to(device)
                batch_targets = batch_targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, use_amp):
                prediction = model(own_flat, own_weights, opp_flat, opp_weights, batch_buckets)
            loss = compute_training_loss(
                prediction.float(), batch_targets, args.loss, args.wdl_scale,
                args.wdl_power, smooth_l1_fn
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.feature.weight.clamp_(-255.0, 255.0)
            batch_n = int(own_flat.shape[0])
            loss_acc = loss_acc + loss.detach().to(torch.float32) * float(batch_n)
            seen += batch_n
        scheduler.step()
        train_loss = float(loss_acc.item()) / max(1, seen)
        val_prediction = validate_v5(
            model, own_indices, own_offsets, opp_indices, opp_offsets, buckets,
            targets, val_order, args.batch_size, pad_length, device,
            prepacked_dual=prepacked_dual, batcher=batcher
        )
        val_loss = float(np.mean(np.abs(val_prediction / TARGET_SCALE - targets[val_order])))
        val_mae = float(np.mean(np.abs(val_prediction - scores[val_order])))
        elapsed = time.perf_counter() - epoch_started
        pos_s = int(seen / max(elapsed, 1e-6))
        log(f"epoch {epoch}/{epochs} train_loss {train_loss:.5f} val_loss {val_loss:.5f} "
            f"val_mae_cp {val_mae:.2f} time {elapsed:.1f}s pos_s {pos_s}")
        if tracker.observe(epoch, val_mae, model, args.early_stop_patience):
            break
    tracker.finalize(model, device, args.float_out, empty_cuda_cache=True)
    return epochs


def _build_v4_metadata(
    args,
    *,
    rows_used: int,
    val_rows: int,
    hidden_units: int,
    hidden_shift: int,
    output_shift: int,
    epochs: int,
    float_mae: float,
    round_trip_mae: float,
    w1_saturation: float,
    w2_saturation: float,
    payload_hash: str,
    container: bytes,
    dual: bool,
    v8_halfka: bool = False,
    output_scale: float | None = None,
) -> dict:
    architecture = {
        "input": INPUT_UNITS,
        "hidden": hidden_units,
        "output_buckets": OUTPUT_BUCKETS,
    }
    if dual:
        architecture["perspectives"] = 2
    metadata = {
        "schema": "koi-nnue-training-metadata-v2",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus": str(args.dataset if args.dataset is not None else args.corpus),
        "rows_used": int(rows_used),
        "val_rows": int(val_rows),
        "feature_set": FEATURE_SET.decode(),
        "quantization": QUANTIZATION.decode(),
        "arch": "v4-dual" if dual else ("v8" if v8_halfka else "v4"),
        "format_version": VERSION if dual else (V8_VERSION if v8_halfka else VERSION),
        "architecture": architecture,
        "activation": "crelu-pair-dual" if dual else "crelu-pair",
        "hidden_shift": hidden_shift,
        "output_shift": output_shift,
    }
    if dual:
        metadata["output_scale"] = output_scale
        metadata["loss"] = args.loss
    metadata.update({
        "epochs": epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "target_scale": TARGET_SCALE,
        "val_mae_cp": float_mae,
        "val_round_trip_mae_cp": round_trip_mae,
        "w1_saturation": w1_saturation,
        "w2_saturation": w2_saturation,
        "payload_sha256": payload_hash,
        "network_sha256": hashlib.sha256(container).hexdigest(),
        "command": " ".join(sys.argv),
    })
    return metadata


def main_v4_dual(args, rng) -> int:
    """Train, quantize, and export a Dual-Perspective HalfKA v4 network ([9216 -> H]x2 -> 8)."""
    device, hidden_units, _ = prepare_dual_training(args)
    limit = args.rows if args.rows > 0 else 0
    (own_indices, own_offsets, opp_indices, opp_offsets, scores, buckets,
     rows, pad_length, prepacked_dual) = _load_dual_training_corpus(
        args, load_binary_dataset_v4_dual, load_text_corpus_v4_dual,
        limit=limit, prepack=True,
    )
    val_order, train_order, targets = split_train_val(rows, args.val_fraction, rng, scores)

    model = KoiNetV4Dual(hidden_units)
    if args.init_nnue is not None:
        init_model_from_nnue_files(
            model, args.init_nnue, dual=True, dual_opp_scale=args.dual_opp_scale
        )
        log(f"warm-started v4-dual from {[str(p) for p in args.init_nnue]} "
            f"(dual_opp_scale={args.dual_opp_scale})")
    epochs = _train_v4_dual_model(
        model, own_indices, own_offsets, opp_indices, opp_offsets, buckets,
        scores, targets, train_order, val_order, pad_length, prepacked_dual,
        args, device, rng,
    )

    tune_order = val_order if val_order.size <= args.tune_samples else \
        rng.choice(val_order, size=args.tune_samples, replace=False)
    mae, hidden_shift, output_shift, best_out_scale, params = _select_v4_dual_quantization(
        model, own_indices, own_offsets, opp_indices, opp_offsets, scores,
        buckets, tune_order, hidden_units, args,
    )
    log(f"selected v4-dual s1={hidden_shift} k3={output_shift} scale={best_out_scale:.2f} "
        f"val_mae_cp {mae:.2f}")
    float_prediction = validate_v5(
        model, own_indices, own_offsets, opp_indices, opp_offsets, buckets,
        targets, val_order, args.batch_size, pad_length, prepacked_dual=prepacked_dual
    )
    float_mae = float(np.mean(np.abs(float_prediction - scores[val_order])))
    w1_saturation, w2_saturation = saturation_fractions(params, hidden_units)
    payload = nnue_payload_v4(params, hidden_units)
    container, payload_hash = nnue_container_v4(
        payload, hidden_units, hidden_shift, output_shift, version=VERSION, dual=True
    )
    metadata = _build_v4_metadata(
        args,
        rows_used=rows,
        val_rows=val_order.size,
        hidden_units=hidden_units,
        hidden_shift=hidden_shift,
        output_shift=output_shift,
        epochs=epochs,
        float_mae=float_mae,
        round_trip_mae=mae,
        w1_saturation=w1_saturation,
        w2_saturation=w2_saturation,
        payload_hash=payload_hash,
        container=container,
        dual=True,
        output_scale=best_out_scale,
    )
    write_nnue_artifact(args.net_out, args.meta_out, container, metadata)
    return 0


def _train_v4_model(
    model,
    indices,
    offsets,
    buckets,
    scores,
    targets,
    train_order,
    val_order,
    pad_length: int,
    prepacked,
    args,
    device,
    rng,
) -> int:
    if args.float_in is not None:
        model.load_state_dict(torch.load(args.float_in, map_location="cpu"))
        log(f"loaded float checkpoint {args.float_in}; skipping training")
    model.to(device)

    v4_param_groups = build_feature_head_param_groups(
        model, args.learning_rate, args.feature_lr_scale
    )
    optimizer = _build_adamw(
        v4_param_groups, lr=args.learning_rate, weight_decay=args.weight_decay, device=device
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    loss_fn = nn.SmoothL1Loss()
    use_amp = bool(getattr(args, "amp", False))
    cache_mb = int(getattr(args, "device_cache_mb", 1536))
    batcher = (
        TensorBatcher(
            own_flat=prepacked,
            opp_flat=None,
            buckets=buckets,
            targets=targets,
            device=device,
            device_cache_mb=cache_mb,
        )
        if isinstance(prepacked, np.ndarray)
        else None
    )
    epochs = args.epochs if args.float_in is None else 0
    tracker = BestCheckpointTracker()
    for epoch in range(epochs):
        model.train()
        epoch_started = time.perf_counter()
        loss_acc = torch.zeros((), dtype=torch.float32, device=device)
        seen = 0
        permutation = rng.permutation(train_order)
        is_resident = batcher is not None and batcher.resident
        iterator = (
            batcher.iter_single(permutation, args.batch_size)
            if is_resident
            else batches(
                indices, offsets, buckets, targets, permutation, args.batch_size, pad_length,
                prepacked=prepacked
            )
        )
        for flat, weights, batch_buckets, batch_targets in iterator:
            if not is_resident:
                flat = flat.to(device)
                if weights is not None:
                    weights = weights.to(device)
                batch_buckets = batch_buckets.to(device)
                batch_targets = batch_targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, use_amp):
                prediction = model(flat, weights, batch_buckets)
            loss = compute_training_loss(
                prediction.float(), batch_targets, args.loss, args.wdl_scale,
                args.wdl_power, loss_fn
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.feature.weight.clamp_(-255.0, 255.0)
            batch_n = int(flat.shape[0])
            loss_acc = loss_acc + loss.detach().to(torch.float32) * float(batch_n)
            seen += batch_n
        prediction = validate(model, indices, offsets, buckets, scores, val_order,
                              args.batch_size, pad_length, device=device, prepacked=prepacked,
                              batcher=batcher)
        val_mae = float(np.mean(np.abs(prediction - scores[val_order])))
        val_loss = float(np.mean(np.abs(prediction / TARGET_SCALE -
                                        scores[val_order] / TARGET_SCALE)))
        elapsed = time.perf_counter() - epoch_started
        pos_s = int(seen / max(elapsed, 1e-6))
        log(
            f"epoch {epoch + 1}/{epochs} train_loss {float(loss_acc.item()) / max(seen, 1):.5f} "
            f"val_loss {val_loss:.5f} val_mae_cp {val_mae:.1f} "
            f"time {elapsed:.1f}s pos_s {pos_s}"
        )
        scheduler.step()
        if tracker.observe(epoch + 1, val_mae, model, args.early_stop_patience):
            break

    tracker.finalize(model, device, args.float_out,
                     empty_cuda_cache=True,
                     saved_prefix="wrote float checkpoint")
    return epochs


def _select_v4_quantization(model, indices, offsets, buckets, scores, tune_order, args):
    best = None
    output_weight = model.output_weight.detach().cpu().numpy().astype(np.float64)
    output_bias = model.output_bias.detach().cpu().numpy().astype(np.float64)
    tune_buckets = buckets[tune_order]
    tune_scores = scores[tune_order]
    half = args.hidden_units // 2
    for hidden_shift in args.hidden_shifts:
        params = quantize_v4(model, hidden_shift, 0)
        hidden = hidden_activations(params, indices, offsets, tune_order, args.hidden_units)
        pairs = hidden[:, :half] * hidden[:, half:]
        inv_scale_sq = 1.0 / (2.0 ** (2 * hidden_shift))
        for output_shift in args.output_shifts:
            shift_mult = 2.0**output_shift
            for out_scale in args.output_scales:
                eff_scale = TARGET_SCALE * float(out_scale) * shift_mult
                out_w_q = np.clip(
                    np.rint(output_weight * eff_scale * inv_scale_sq),
                    -W2_LIMIT, W2_LIMIT,
                ).astype(np.int64)
                out_b_q = np.rint(output_bias * eff_scale).astype(np.int64)
                candidate = (out_b_q[tune_buckets] + (pairs * out_w_q[tune_buckets]).sum(axis=1)) >> output_shift
                mae = float(np.mean(np.abs(candidate - tune_scores)))
                log(f"quantization v4 s1={hidden_shift} k3={output_shift} scale={out_scale:.2f} val_mae_cp {mae:.1f}")
                if best is None or mae < best[0]:
                    best = (mae, hidden_shift, output_shift, {
                        "feature_weights": params["feature_weights"],
                        "hidden_bias": params["hidden_bias"],
                        "output_weights": out_w_q,
                        "output_bias": out_b_q,
                        "hidden_shift": hidden_shift,
                        "output_shift": output_shift,
                    })
    assert best is not None
    return best


def _load_v4_training_corpus(args):
    started = time.perf_counter()
    limit = args.rows if args.rows > 0 else 0
    if args.dataset is not None:
        indices, offsets, scores = load_binary_dataset(args.dataset, limit)
    else:
        indices, offsets, scores = load_text_corpus(
            args.corpus, limit, workers=int(getattr(args, "workers", 1))
        )
    if offsets.size <= 1:
        raise TrainerError("dataset has no usable rows")
    buckets = piece_count_buckets(offsets)
    pad_length = max(1, int((offsets[1:] - offsets[:-1]).max()))
    prepacked = _prepack_padded_idx(indices, offsets, pad_length, INPUT_UNITS)
    log(
        f"loaded {offsets.size - 1} rows ({indices.size / max(offsets.size - 1, 1):.1f} "
        f"active, pad {pad_length}) in {time.perf_counter() - started:.2f}s"
    )
    return indices, offsets, scores, buckets, pad_length, prepacked


def main_v4(args, rng, *, v8_halfka: bool) -> int:
    device = resolve_training_device(getattr(args, "device", None))
    log(_describe_device(device))
    indices, offsets, scores, buckets, pad_length, prepacked = _load_v4_training_corpus(args)
    val_order, train_order, targets = split_train_val(
        offsets.size - 1, args.val_fraction, rng, scores, target_dtype=np.float64
    )

    model = KoiNet(args.hidden_units)
    if args.init_nnue is not None:
        init_model_from_nnue_files(model, args.init_nnue, dual=False)
        log(f"warm-started v4 from {[str(p) for p in args.init_nnue]}")
    epochs = _train_v4_model(
        model, indices, offsets, buckets, scores, targets, train_order, val_order,
        pad_length, prepacked, args, device, rng,
    )

    tune_order = val_order if val_order.size <= args.tune_samples else \
        rng.choice(val_order, size=args.tune_samples, replace=False)
    mae, hidden_shift, output_shift, params = _select_v4_quantization(
        model, indices, offsets, buckets, scores, tune_order, args
    )
    log(f"selected v4 s1={hidden_shift} k3={output_shift} val_mae_cp {mae:.1f}")

    float_mae = float(np.mean(np.abs(
        validate(model, indices, offsets, buckets, scores, val_order,
                 args.batch_size, pad_length, prepacked=prepacked) - scores[val_order]
    )))
    w1_saturation, w2_saturation = saturation_fractions(params, args.hidden_units)
    payload = nnue_payload_v4(params, args.hidden_units)
    container, payload_hash = nnue_container_v4(
        payload, args.hidden_units, hidden_shift, output_shift,
        version=(V8_VERSION if v8_halfka else VERSION))
    metadata = _build_v4_metadata(
        args,
        rows_used=offsets.size - 1,
        val_rows=val_order.size,
        hidden_units=args.hidden_units,
        hidden_shift=hidden_shift,
        output_shift=output_shift,
        epochs=epochs,
        float_mae=float_mae,
        round_trip_mae=mae,
        w1_saturation=w1_saturation,
        w2_saturation=w2_saturation,
        payload_hash=payload_hash,
        container=container,
        dual=False,
        v8_halfka=v8_halfka,
    )
    write_nnue_artifact(args.net_out, args.meta_out, container, metadata)
    return 0


def validate_cli_args(args: argparse.Namespace) -> None:
    """Fail closed on invalid CLI arguments before loading corpora or training."""
    if args.rows < 0:
        raise TrainerError("--rows must be >= 0")
    if args.epochs < 0:
        raise TrainerError("--epochs must be >= 0")
    if args.early_stop_patience < 0:
        raise TrainerError("--early-stop-patience must be >= 0")
    if args.batch_size < 1:
        raise TrainerError("--batch-size must be >= 1")
    if args.threads < 1:
        raise TrainerError("--threads must be >= 1")
    if args.tune_samples < 0:
        raise TrainerError("--tune-samples must be >= 0")
    if getattr(args, "device_cache_mb", 0) < 0:
        raise TrainerError("--device-cache-mb must be >= 0")
    if getattr(args, "workers", 1) < 1:
        raise TrainerError("--workers must be >= 1")
    if not math.isfinite(args.val_fraction) or not (0.0 < args.val_fraction < 1.0):
        raise TrainerError("--val-fraction must be finite and strictly between 0 and 1")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        raise TrainerError("--learning-rate must be finite and > 0")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0.0:
        raise TrainerError("--weight-decay must be finite and >= 0")
    if not math.isfinite(args.wdl_scale) or args.wdl_scale <= 0.0:
        raise TrainerError("--wdl-scale must be finite and > 0")
    if not math.isfinite(args.wdl_power) or args.wdl_power <= 0.0:
        raise TrainerError("--wdl-power must be finite and > 0")
    if not math.isfinite(args.feature_lr_scale) or args.feature_lr_scale < 0.0:
        raise TrainerError("--feature-lr-scale must be finite and >= 0")
    if not math.isfinite(args.dual_opp_scale):
        raise TrainerError("--dual-opp-scale must be finite")
    for scale in args.output_scales:
        if not math.isfinite(scale) or scale <= 0.0:
            raise TrainerError("--output-scales values must be finite and > 0")
    for flag, shifts in (
        ("--hidden-shifts", args.hidden_shifts),
        ("--output-shifts", args.output_shifts),
        ("--l1-shifts", args.l1_shifts),
    ):
        for shift in shifts:
            if shift < 0 or shift > MAX_SHIFT:
                raise TrainerError(f"{flag} values must be in 0..{MAX_SHIFT}, got {shift}")
    if args.net_out.exists() and not args.net_out.is_file():
        raise TrainerError(f"--net-out is not a regular file: {args.net_out}")
    if args.meta_out.exists() and not args.meta_out.is_file():
        raise TrainerError(f"--meta-out is not a regular file: {args.meta_out}")
    if _same_path(args.net_out, args.meta_out):
        raise TrainerError(f"--net-out and --meta-out must differ: {args.net_out}")
    if args.float_out is not None:
        if args.float_out.exists() and not args.float_out.is_file():
            raise TrainerError(f"--float-out is not a regular file: {args.float_out}")
        if _same_path(args.float_out, args.net_out) or _same_path(args.float_out, args.meta_out):
            raise TrainerError(f"--float-out must differ from --net-out and --meta-out: {args.float_out}")
    if args.float_in is not None and not args.float_in.is_file():
        raise TrainerError(f"float checkpoint not found: {args.float_in}")
    if args.init_nnue is not None:
        for path in args.init_nnue:
            if not path.is_file():
                raise TrainerError(f"--init-nnue file not found: {path}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if torch is None:
        print("train_nnue_koi.py: PyTorch is required for training (pip install torch)",
              file=sys.stderr)
        return 2
    if args.dataset is None and args.corpus is None:
        print("train_nnue_koi.py: pass --dataset or --corpus", file=sys.stderr)
        return 2
    try:
        validate_cli_args(args)
        torch.set_num_threads(max(1, args.threads))
        rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        # `--arch v8` is the halfka-only layout in the version-8 container.  The
        # threat-input form (v6 math) lost three straight matches against the
        # halfka-only nets, so it is no longer what "v8" means.
        if args.arch == "v4-dual":
            return main_v4_dual(args, rng)
        if args.arch == "v6":
            return main_v6(args, rng)
        if args.arch == "v5":
            return main_v5(args, rng)
        return main_v4(args, rng, v8_halfka=(args.arch == "v8"))
    except TrainerError as error:
        print(f"train_nnue_koi.py: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
