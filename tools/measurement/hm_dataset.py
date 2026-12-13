#!/usr/bin/env python3
"""HalfKA-HM (`halfka-hm-v2` and `halfka-hm32-v1`) encoder and mmap dataset builder.

Produces zero-copy memory-mapped training datasets optimized for Apple Silicon
unified memory (Mac mini M4) and PyTorch MPS / CUDA / CPU trainers:

    <out_dir>/
        own.bin      (N, 32) uint16  — side-to-move sparse feature indices, padded with input_units
        opp.bin      (N, 32) uint16  — opponent sparse feature indices, padded with input_units
        buckets.bin  (N,)    uint8   — piece-count output bucket in 0..7
        scores.bin   (N,)    int16   — side-to-move centipawn score clamped to [-max_abs_cp, max_abs_cp]
        results.bin  (N,)    float32 — side-to-move game result in {0.0, 0.5, 1.0} (NaN if absent)
        meta.json                    — schema, feature set, row count, dtype, and source metadata

The feature definitions match ``src/koi/evaluation_features.hpp`` bit for bit:

* ``halfka-hm-v2`` (10 king buckets x 12 piece planes x 64 squares = 7680 inputs, used by v9..v13)
* ``halfka-hm32-v1`` (32 king buckets x 12 piece planes x 64 squares = 24576 inputs, used by v14)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import pathlib
import sys
import tempfile
import time
from typing import Any

import numpy as np

HM10_FEATURE_SET = "halfka-hm-v2"
HM10_KING_BUCKETS = 10
HM10_INPUT_UNITS = HM10_KING_BUCKETS * 768  # 7680

HM32_FEATURE_SET = "halfka-hm32-v1"
HM32_KING_BUCKETS = 32
HM32_INPUT_UNITS = HM32_KING_BUCKETS * 768  # 24576

MAX_ACTIVE = 32
OUTPUT_BUCKETS = 8
DEFAULT_MAX_ABS_CP = 4000
MMAP_SCHEMA = "koi-hm-mmap-v1"

# Exact copy of kKingBuckets in src/koi/evaluation_features.hpp (rank 0..7, mirrored file 0..3).
KING_BUCKET_10_TABLE: tuple[int, ...] = (
    0, 1, 2, 3,  # rank 0
    4, 4, 5, 5,  # rank 1
    6, 6, 7, 7,  # rank 2
    6, 6, 7, 7,  # rank 3
    8, 8, 8, 8,  # rank 4
    8, 8, 8, 8,  # rank 5
    9, 9, 9, 9,  # rank 6
    9, 9, 9, 9,  # rank 7
)

# Maps each of the 32 mirrored king squares (hm32 bucket) to its hm10 bucket.
HM32_TO_HM10_BUCKET: tuple[int, ...] = KING_BUCKET_10_TABLE

_PIECE_INFO: dict[str, tuple[int, int, bool, bool]] = {
    # char: (white_plane * 64, black_plane * 64, is_white, is_king)
    "P": (0 * 64, 6 * 64, True, False),
    "N": (1 * 64, 7 * 64, True, False),
    "B": (2 * 64, 8 * 64, True, False),
    "R": (3 * 64, 9 * 64, True, False),
    "Q": (4 * 64, 10 * 64, True, False),
    "K": (5 * 64, 11 * 64, True, True),
    "p": (6 * 64, 0 * 64, False, False),
    "n": (7 * 64, 1 * 64, False, False),
    "b": (8 * 64, 2 * 64, False, False),
    "r": (9 * 64, 3 * 64, False, False),
    "q": (10 * 64, 4 * 64, False, False),
    "k": (11 * 64, 5 * 64, False, True),
}


def _build_king_tables(hm32: bool) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Precompute (bucket_base, sq_xor) for all 64 king squares for white and black."""
    white_tbl: list[tuple[int, int]] = []
    black_tbl: list[tuple[int, int]] = []
    for ksq in range(64):
        for flip_v, target in ((0, white_tbl), (56, black_tbl)):
            ksq_v = ksq ^ flip_v
            file_idx = ksq_v & 7
            rank_idx = ksq_v >> 3
            flip_h = 7 if file_idx >= 4 else 0
            file_0_3 = (file_idx ^ 7) if file_idx >= 4 else file_idx
            slot32 = rank_idx * 4 + file_0_3
            bucket = slot32 if hm32 else KING_BUCKET_10_TABLE[slot32]
            target.append((bucket * 768, flip_v ^ flip_h))
    return tuple(white_tbl), tuple(black_tbl)


_HM10_WHITE_KING_TBL, _HM10_BLACK_KING_TBL = _build_king_tables(hm32=False)
_HM32_WHITE_KING_TBL, _HM32_BLACK_KING_TBL = _build_king_tables(hm32=True)


class HmDatasetError(RuntimeError):
    """Raised for malformed corpora, invalid dimensions, or corrupt mmap directories."""


def feature_spec(feature_set: str) -> tuple[int, int]:
    """Return ``(num_king_buckets, input_units)`` for a supported HalfKA-HM feature set."""
    if feature_set == HM10_FEATURE_SET:
        return HM10_KING_BUCKETS, HM10_INPUT_UNITS
    if feature_set == HM32_FEATURE_SET:
        return HM32_KING_BUCKETS, HM32_INPUT_UNITS
    raise HmDatasetError(
        f"unsupported feature set {feature_set!r}; expected {HM10_FEATURE_SET!r} or {HM32_FEATURE_SET!r}"
    )


def output_bucket_for_piece_count(piece_count: int) -> int:
    """Match C++ piece-count output bucket: ``min(7, (32 - min(32, pieces)) // 4)``."""
    return 0 if piece_count > 32 else min(7, (32 - piece_count) // 4)


def encode_fen_hm(
    fen: str,
    *,
    feature_set: str = HM10_FEATURE_SET,
    mirror_h: bool = False,
) -> tuple[list[int], list[int], int] | None:
    """Encode a FEN into ``(own_indices, opp_indices, output_bucket)`` for HalfKA-HM.

    Matches ``EvaluationFeatureExtractor::encode_sparse_v9`` (``halfka-hm-v2``)
    and ``encode_sparse_v14`` (``halfka-hm32-v1``) in C++ bit for bit.
    """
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

    piece_info = _PIECE_INFO
    pieces: list[tuple[int, int, int]] = []  # (sq, white_plane_off, black_plane_off)
    w_king = -1
    b_king = -1
    h_mask = 7 if mirror_h else 0
    for r_idx, rank_str in enumerate(ranks):
        rank_base = (7 - r_idx) * 8
        file_idx = 0
        for ch in rank_str:
            info = piece_info.get(ch)
            if info is not None:
                if file_idx >= 8:
                    return None
                sq = (rank_base + file_idx) ^ h_mask
                w_off, b_off, is_white, is_king = info
                pieces.append((sq, w_off, b_off))
                if is_king:
                    if is_white:
                        w_king = sq
                    else:
                        b_king = sq
                file_idx += 1
            elif "1" <= ch <= "8":
                file_idx += ord(ch) - 48
            else:
                return None
        if file_idx != 8:
            return None
    if w_king < 0 or b_king < 0:
        return None

    if feature_set == HM10_FEATURE_SET:
        w_base, w_xor = _HM10_WHITE_KING_TBL[w_king]
        b_base, b_xor = _HM10_BLACK_KING_TBL[b_king]
    elif feature_set == HM32_FEATURE_SET:
        w_base, w_xor = _HM32_WHITE_KING_TBL[w_king]
        b_base, b_xor = _HM32_BLACK_KING_TBL[b_king]
    else:
        raise HmDatasetError(f"unsupported feature set {feature_set!r}")

    w_idx = [w_base + w_off + (sq ^ w_xor) for sq, w_off, _ in pieces]
    b_idx = [b_base + b_off + (sq ^ b_xor) for sq, _, b_off in pieces]
    w_idx.sort()
    b_idx.sort()
    if len(w_idx) > MAX_ACTIVE:
        w_idx = w_idx[:MAX_ACTIVE]
        b_idx = b_idx[:MAX_ACTIVE]
    bucket = output_bucket_for_piece_count(len(pieces))
    if stm_white:
        return w_idx, b_idx, bucket
    return b_idx, w_idx, bucket


def _parse_result_token(token: str, *, white_pov: bool, stm_white: bool) -> float:
    text = token.strip().lower()
    if text in ("1-0", "1", "1.0", "win", "w"):
        val = 1.0
    elif text in ("0-1", "-1", "0", "0.0", "loss", "l"):
        val = 0.0
    elif text in ("1/2-1/2", "0.5", "draw", "d"):
        val = 0.5
    else:
        try:
            val = float(text)
        except ValueError:
            return float("nan")
        if not math.isfinite(val):
            return float("nan")
        if val < 0.0:
            val = 0.0
        elif val > 1.0:
            val = 1.0
    if white_pov and not stm_white:
        return 1.0 - val
    return val


def parse_corpus_line(
    raw_line: str,
    *,
    max_abs_cp: int = DEFAULT_MAX_ABS_CP,
    input_format: str = "auto",
) -> tuple[str, int, float] | None:
    """Parse one text line into ``(fen, stm_cp, stm_result)``.

    Supports:
    * Koi semicolon format: ``FEN;stm_cp[;best_move[;stm_result]]``
    * Bullet pipe format: ``FEN | white_cp | white_result`` (converted to STM POV)
    """
    text = raw_line.strip()
    if not text or text.startswith("#"):
        return None
    use_pipe = (input_format == "bullet") or (input_format == "auto" and "|" in text and ";" not in text)
    if use_pipe:
        parts = text.split("|")
        if len(parts) < 2:
            return None
        fen = parts[0].strip()
        fields = fen.split()
        if len(fields) < 2 or fields[1] not in ("w", "b"):
            return None
        stm_white = fields[1] == "w"
        try:
            white_cp = int(round(float(parts[1].strip())))
        except (ValueError, OverflowError):
            return None
        if abs(white_cp) > max_abs_cp:
            return None
        stm_cp = white_cp if stm_white else -white_cp
        res = (
            _parse_result_token(parts[2], white_pov=True, stm_white=stm_white)
            if len(parts) >= 3
            else float("nan")
        )
        return fen, stm_cp, res

    parts = text.split(";")
    if len(parts) < 2:
        return None
    fen = parts[0].strip()
    fields = fen.split()
    if len(fields) < 2 or fields[1] not in ("w", "b"):
        return None
    stm_white = fields[1] == "w"
    try:
        stm_cp = int(round(float(parts[1].strip())))
    except (ValueError, OverflowError):
        return None
    if abs(stm_cp) > max_abs_cp:
        return None
    res = float("nan")
    if len(parts) >= 4 and parts[3].strip():
        res = _parse_result_token(parts[3], white_pov=False, stm_white=stm_white)
    elif len(parts) == 3 and parts[2].strip() in ("0", "0.0", "0.5", "1", "1.0", "1-0", "0-1", "1/2-1/2"):
        res = _parse_result_token(parts[2], white_pov=False, stm_white=stm_white)
    return fen, stm_cp, res


def _encode_chunk_worker(
    payload: tuple[list[str], str, int, str, bool]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lines, feature_set, max_abs_cp, input_format, mirror_h = payload
    _, input_units = feature_spec(feature_set)
    cap = len(lines) * (2 if mirror_h else 1)
    own = np.full((cap, MAX_ACTIVE), input_units, dtype=np.uint16)
    opp = np.full((cap, MAX_ACTIVE), input_units, dtype=np.uint16)
    buckets = np.empty(cap, dtype=np.uint8)
    scores = np.empty(cap, dtype=np.int16)
    results = np.empty(cap, dtype=np.float32)
    count = 0
    for line in lines:
        parsed = parse_corpus_line(line, max_abs_cp=max_abs_cp, input_format=input_format)
        if parsed is None:
            continue
        fen, stm_cp, stm_res = parsed
        encoded = encode_fen_hm(fen, feature_set=feature_set, mirror_h=False)
        if encoded is None:
            continue
        own_idx, opp_idx, bucket = encoded
        own[count, : len(own_idx)] = own_idx
        opp[count, : len(opp_idx)] = opp_idx
        buckets[count] = bucket
        scores[count] = max(-32767, min(32767, stm_cp))
        results[count] = stm_res
        count += 1
        if mirror_h:
            m_enc = encode_fen_hm(fen, feature_set=feature_set, mirror_h=True)
            if m_enc is not None:
                m_own, m_opp, m_bucket = m_enc
                own[count, : len(m_own)] = m_own
                opp[count, : len(m_opp)] = m_opp
                buckets[count] = m_bucket
                scores[count] = max(-32767, min(32767, stm_cp))
                results[count] = stm_res
                count += 1
    return (
        own[:count].copy(),
        opp[:count].copy(),
        buckets[:count].copy(),
        scores[:count].copy(),
        results[:count].copy(),
    )


def build_mmap_dataset(
    inputs: list[pathlib.Path],
    out_dir: pathlib.Path,
    *,
    feature_set: str = HM10_FEATURE_SET,
    max_abs_cp: int = DEFAULT_MAX_ABS_CP,
    input_format: str = "auto",
    limit: int = 0,
    mirror_h: bool = False,
    workers: int = 1,
    chunk_lines: int = 32768,
) -> dict[str, Any]:
    """Encode one or more text corpora into a zero-copy mmap dataset directory."""
    num_buckets, input_units = feature_spec(feature_set)
    if limit < 0:
        raise HmDatasetError("--limit must be >= 0")
    if workers < 1:
        raise HmDatasetError("--workers must be >= 1")
    if max_abs_cp < 1 or max_abs_cp > 32767:
        raise HmDatasetError("--max-abs-cp must be in 1..32767")
    if not inputs:
        raise HmDatasetError("at least one input corpus file is required")
    for path in inputs:
        if not path.is_file():
            raise HmDatasetError(f"input corpus not found: {path}")
    if out_dir.exists() and not out_dir.is_dir():
        raise HmDatasetError(f"output path is not a directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    own_path = out_dir / "own.bin"
    opp_path = out_dir / "opp.bin"
    buckets_path = out_dir / "buckets.bin"
    scores_path = out_dir / "scores.bin"
    results_path = out_dir / "results.bin"

    total_rows = 0
    has_results = False

    def _iter_line_chunks():
        buf: list[str] = []
        for path in inputs:
            with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                for line in handle:
                    buf.append(line)
                    if len(buf) >= chunk_lines:
                        yield buf
                        buf = []
        if buf:
            yield buf

    with (
        own_path.open("wb") as f_own,
        opp_path.open("wb") as f_opp,
        buckets_path.open("wb") as f_bkt,
        scores_path.open("wb") as f_scr,
        results_path.open("wb") as f_res,
    ):
        def _write_chunk(own_c, opp_c, bkt_c, scr_c, res_c) -> bool:
            nonlocal total_rows, has_results
            n = int(scr_c.size)
            if n == 0:
                return False
            if limit and total_rows + n > limit:
                take = limit - total_rows
                own_c = own_c[:take]
                opp_c = opp_c[:take]
                bkt_c = bkt_c[:take]
                scr_c = scr_c[:take]
                res_c = res_c[:take]
                n = take
            if n == 0:
                return True
            f_own.write(np.ascontiguousarray(own_c, dtype="<u2").tobytes())
            f_opp.write(np.ascontiguousarray(opp_c, dtype="<u2").tobytes())
            f_bkt.write(np.ascontiguousarray(bkt_c, dtype=np.uint8).tobytes())
            f_scr.write(np.ascontiguousarray(scr_c, dtype="<i2").tobytes())
            f_res.write(np.ascontiguousarray(res_c, dtype="<f4").tobytes())
            if not has_results and bool(np.any(np.isfinite(res_c))):
                has_results = True
            total_rows += n
            return bool(limit and total_rows >= limit)

        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                pending = []
                for lines in _iter_line_chunks():
                    pending.append(
                        pool.submit(
                            _encode_chunk_worker,
                            (lines, feature_set, max_abs_cp, input_format, mirror_h),
                        )
                    )
                    if len(pending) >= workers * 2:
                        if _write_chunk(*pending.pop(0).result()):
                            for fut in pending:
                                fut.cancel()
                            pending.clear()
                            break
                for fut in pending:
                    if _write_chunk(*fut.result()):
                        break
        else:
            for lines in _iter_line_chunks():
                if _write_chunk(
                    *_encode_chunk_worker((lines, feature_set, max_abs_cp, input_format, mirror_h))
                ):
                    break

    if total_rows == 0:
        raise HmDatasetError("no usable rows were encoded from the input corpora")

    elapsed = time.perf_counter() - started
    meta = {
        "schema": MMAP_SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "feature_set": feature_set,
        "num_king_buckets": num_buckets,
        "input_units": input_units,
        "pad_idx": input_units,
        "max_active": MAX_ACTIVE,
        "rows": total_rows,
        "index_dtype": "uint16",
        "score_dtype": "int16",
        "bucket_dtype": "uint8",
        "result_dtype": "float32",
        "has_results": has_results,
        "mirror_h": mirror_h,
        "max_abs_cp": max_abs_cp,
        "sources": [str(p) for p in inputs],
        "encode_seconds": round(elapsed, 3),
    }
    meta_path = out_dir / "meta.json"
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=out_dir,
            prefix=".meta.json.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            handle.write(json.dumps(meta, indent=2) + "\n")
            handle.flush()
        os.replace(tmp_path, meta_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return meta


def _infer_dtype(file_bytes: int, rows: int, cols: int, explicit: str | None, name: str) -> np.dtype:
    if explicit is not None:
        return np.dtype(explicit).newbyteorder("<")
    if rows <= 0 or cols <= 0:
        raise HmDatasetError(f"invalid dataset dimensions rows={rows}, cols={cols}")
    itemsize = file_bytes // (rows * cols)
    if file_bytes != rows * cols * itemsize:
        raise HmDatasetError(f"{name} size {file_bytes} does not divide evenly by {rows}x{cols}")
    if name in ("own.bin", "opp.bin"):
        if itemsize == 2:
            return np.dtype("<u2")
        if itemsize == 4:
            return np.dtype("<i4")
    if name == "scores.bin":
        if itemsize == 2:
            return np.dtype("<i2")
        if itemsize == 4:
            return np.dtype("<i4")
    if name == "buckets.bin":
        if itemsize == 1:
            return np.dtype("u1")
        if itemsize == 4:
            return np.dtype("<i4")
        if itemsize == 8:
            return np.dtype("<i8")
    raise HmDatasetError(f"cannot infer dtype for {name} (itemsize={itemsize})")


class MmapHmDataset:
    """Zero-copy memory-mapped reader for HalfKA-HM datasets (HM10 and HM32)."""

    def __init__(self, directory: pathlib.Path, *, limit: int = 0) -> None:
        self.directory = pathlib.Path(directory)
        if not self.directory.is_dir():
            raise HmDatasetError(f"mmap dataset directory not found: {self.directory}")
        meta_path = self.directory / "meta.json"
        if not meta_path.is_file():
            raise HmDatasetError(f"meta.json not found in {self.directory}")
        try:
            self.meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HmDatasetError(f"cannot read {meta_path}: {exc}") from exc

        self.feature_set = str(self.meta.get("feature_set", HM10_FEATURE_SET))
        self.num_king_buckets, self.input_units = feature_spec(self.feature_set)
        self.pad_idx = int(self.meta.get("pad_idx", self.input_units))
        self.max_active = int(self.meta.get("max_active", MAX_ACTIVE))
        raw_rows = int(self.meta.get("rows", 0))
        if raw_rows <= 0:
            raise HmDatasetError(f"{meta_path} has invalid rows={raw_rows}")
        self.rows = min(raw_rows, limit) if limit > 0 else raw_rows

        own_path = self.directory / "own.bin"
        opp_path = self.directory / "opp.bin"
        bkt_path = self.directory / "buckets.bin"
        scr_path = self.directory / "scores.bin"
        res_path = self.directory / "results.bin"
        for required in (own_path, opp_path, bkt_path, scr_path):
            if not required.is_file():
                raise HmDatasetError(f"missing required mmap file: {required}")

        idx_dtype = _infer_dtype(
            own_path.stat().st_size, raw_rows, self.max_active,
            self.meta.get("index_dtype"), "own.bin",
        )
        bkt_dtype = _infer_dtype(
            bkt_path.stat().st_size, raw_rows, 1,
            self.meta.get("bucket_dtype"), "buckets.bin",
        )
        scr_dtype = _infer_dtype(
            scr_path.stat().st_size, raw_rows, 1,
            self.meta.get("score_dtype"), "scores.bin",
        )

        self.own = np.memmap(own_path, dtype=idx_dtype, mode="r", shape=(raw_rows, self.max_active))[: self.rows]
        self.opp = np.memmap(opp_path, dtype=idx_dtype, mode="r", shape=(raw_rows, self.max_active))[: self.rows]
        self.buckets = np.memmap(bkt_path, dtype=bkt_dtype, mode="r", shape=(raw_rows,))[: self.rows]
        self.scores = np.memmap(scr_path, dtype=scr_dtype, mode="r", shape=(raw_rows,))[: self.rows]
        if res_path.is_file() and res_path.stat().st_size >= raw_rows * 4:
            self.results: np.ndarray | None = np.memmap(
                res_path, dtype="<f4", mode="r", shape=(raw_rows,)
            )[: self.rows]
            self.has_results = bool(self.meta.get("has_results", True))
        else:
            self.results = None
            self.has_results = False

    def close(self) -> None:
        for attr in ("own", "opp", "buckets", "scores", "results"):
            arr = getattr(self, attr, None)
            if arr is not None:
                base = getattr(arr, "_mmap", None) or getattr(getattr(arr, "base", None), "_mmap", None)
                if base is not None:
                    try:
                        base.close()
                    except OSError:
                        pass
                setattr(self, attr, None)

    def __enter__(self) -> "MmapHmDataset":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def read_block(
        self, indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Gather a contiguous block of rows normalized to trainer dtypes."""
        own_b = np.ascontiguousarray(self.own[indices], dtype=np.int32)
        opp_b = np.ascontiguousarray(self.opp[indices], dtype=np.int32)
        if self.pad_idx != self.input_units:
            # Normalize legacy -1 / custom pad markers to input_units.
            own_b = np.where((own_b < 0) | (own_b >= self.input_units), self.input_units, own_b)
            opp_b = np.where((opp_b < 0) | (opp_b >= self.input_units), self.input_units, opp_b)
        bkt_b = np.ascontiguousarray(self.buckets[indices], dtype=np.int32)
        scr_b = np.ascontiguousarray(self.scores[indices], dtype=np.float32)
        res_b = (
            np.ascontiguousarray(self.results[indices], dtype=np.float32)
            if self.results is not None and self.has_results
            else None
        )
        return own_b, opp_b, bkt_b, scr_b, res_b


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        type=pathlib.Path,
        nargs="+",
        required=True,
        help="one or more text corpus files (FEN;cp[;move[;res]] or FEN | cp | res)",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        required=True,
        help="output directory for mmap dataset files",
    )
    parser.add_argument(
        "--feature-set",
        choices=[HM10_FEATURE_SET, HM32_FEATURE_SET],
        default=HM10_FEATURE_SET,
        help=f"HalfKA-HM feature set (default: {HM10_FEATURE_SET})",
    )
    parser.add_argument(
        "--format",
        choices=["auto", "koi", "bullet"],
        default="auto",
        help="input text line format (default: auto)",
    )
    parser.add_argument("--max-abs-cp", type=int, default=DEFAULT_MAX_ABS_CP)
    parser.add_argument("--limit", type=int, default=0, help="0 = encode all usable rows")
    parser.add_argument(
        "--mirror-h",
        action="store_true",
        help="also emit horizontally mirrored board copy for each row",
    )
    parser.add_argument("--workers", type=int, default=1, help="worker processes (default: 1)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        meta = build_mmap_dataset(
            args.input,
            args.out_dir,
            feature_set=args.feature_set,
            max_abs_cp=args.max_abs_cp,
            input_format=args.format,
            limit=args.limit,
            mirror_h=args.mirror_h,
            workers=args.workers,
        )
    except HmDatasetError as exc:
        print(f"hm_dataset.py: {exc}", file=sys.stderr)
        return 2
    rate = int(meta["rows"] / max(float(meta["encode_seconds"]), 1e-6))
    print(
        f"wrote {meta['rows']} rows ({meta['feature_set']}, {meta['index_dtype']}) "
        f"to {args.out_dir} in {meta['encode_seconds']:.2f}s ({rate} pos/s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
