"""Binary training corpus encoder for Koi NNUE (``koi-dataset-v2``).

Converts the text corpus written by ``gen_training_data.py``
(``FEN;cp;best_move`` rows) into the sparse binary dataset consumed by the
v5 trainers.  Rows whose FEN is invalid, whose score is missing, or whose
score exceeds the corpus score limit are skipped, matching the label filters.

Format (little-endian):

    magic "KOI-DATA" (8 bytes)
    u32 version (2)
    u16 group count (2)
    per group: u16 feature-set length, feature-set string
        (group A ``halfka-king-bucket-v1``, group B ``threat-pairs-v1``)
    u64 position count
    per record:
        u16 counts[4]        (A side to move, B side to move, A opponent,
                              B opponent)
        u16 indices[...]     (strictly increasing inside each block)
        i32 score_cp         (side-to-move relative)

Both perspectives are stored because the opponent's perspective-normalized
features cannot be derived from the side-to-move list alone.  The version 1
reader is retained for ``info`` and regression tests.

Writing is streaming and resumable.  A checkpoint state file
(``<output>.state.json``) records the input byte offset, the record count, and
the number of record bytes written; ``--resume`` seeks back to that offset and
continues appending.  ``--limit N`` stops after N new records and keeps the
checkpoint, which makes long corpus encodes restartable; a run that reaches
the end of the input writes the final record count into the header and removes
the state file.

Usage:
  python tools/measurement/koi_dataset.py encode `
      --input artifacts/training/labels.txt --output artifacts/training/koi-dataset-v2.bin
  python tools/measurement/koi_dataset.py info --input artifacts/training/koi-dataset-v2.bin
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import koi_chess as chess

FEATURE_SET = "halfka-king-bucket-v1"
THREAT_FEATURE_SET = "threat-pairs-v1"
GROUP_FEATURE_SETS = (FEATURE_SET, THREAT_FEATURE_SET)
MAGIC = b"KOI-DATA"
VERSION = 2
V1_VERSION = 1
STATE_SCHEMA = "koi-dataset-v2-state"
V1_STATE_SCHEMA = "koi-dataset-v1-state"
INPUT_UNITS = 12 * 12 * 64
THREAT_BUCKET_UNITS = 2304
THREAT_INPUT_UNITS = 12 * THREAT_BUCKET_UNITS
TOTAL_INPUT_UNITS = INPUT_UNITS + THREAT_INPUT_UNITS
SPARSE_CAPACITY = 64
THREAT_SPARSE_CAPACITY = 128
V5_SPARSE_CAPACITY = 160
MAX_ABS_CP = 4000
FLUSH_RECORDS = 4096
FEATURE_SET_BYTES = FEATURE_SET.encode("utf-8")
THREAT_FEATURE_SET_BYTES = THREAT_FEATURE_SET.encode("utf-8")


def header_bytes() -> int:
    payload = 8 + 4 + 2 + 8
    for name in (FEATURE_SET_BYTES, THREAT_FEATURE_SET_BYTES):
        payload += 2 + len(name)
    return payload


def header_bytes_v1() -> int:
    """Header size for the single-group ``koi-dataset-v1`` layout."""
    return 8 + 4 + 2 + len(FEATURE_SET_BYTES) + 8


HEADER_BYTES = header_bytes()


class DatasetError(Exception):
    """A user-facing encoder error."""


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def perspective_square(square: int, perspective: chess.Color) -> int:
    """Square in the given real-color perspective (black mirrors vertically)."""
    return square if perspective == chess.WHITE else square ^ 56


def king_bucket_for(board: chess.Board, perspective: chess.Color) -> int:
    """Own-king bucket 0..11 for a real-color perspective (0 when absent)."""
    king_square = board.king(perspective)
    if king_square is None:
        return 0
    square = perspective_square(king_square, perspective)
    file = square & 7
    rank = square >> 3
    mirrored_file = file + 4 if file < 4 else file
    if rank <= 2:
        zone = 0
    elif rank <= 5:
        zone = 1
    else:
        zone = 2
    return zone * 4 + (mirrored_file - 4)


def king_bucket(board: chess.Board) -> int:
    """Own-king bucket 0..11 in the side-to-move perspective (0 when absent)."""
    return king_bucket_for(board, board.turn)


def halfka_king_bucket_indices_for(
    board: chess.Board, perspective: chess.Color
) -> list[int]:
    """Active sparse indices of ``halfka-king-bucket-v1`` in one perspective."""
    mirror = perspective == chess.BLACK
    base = king_bucket_for(board, perspective) * 768
    indices: list[int] = []
    for square, piece in board.piece_map().items():
        own = piece.color == perspective
        plane = piece.piece_type - 1 if own else piece.piece_type + 5
        indices.append(base + plane * 64 + (square ^ 56 if mirror else square))
    indices.sort()
    return indices


def halfka_king_bucket_indices(board: chess.Board) -> list[int]:
    """Active sparse indices of ``halfka-king-bucket-v1`` for one position."""
    return halfka_king_bucket_indices_for(board, board.turn)


def attacks_mask(board: chess.Board, square: int) -> int:
    """Pseudo-legal attack bitboard of the piece on ``square``."""
    return board.attacks_mask(square)


def threat_pairs_indices(
    board: chess.Board, perspective: chess.Color | None = None
) -> list[int]:
    """Sorted, deduplicated ``threat-pairs-v1`` indices for one perspective.

    Every attack relation in the position (either colour attacking the other)
    contributes one input, expressed in the requested perspective's
    coordinates, so both perspectives see the same relations.  Non-slider
    families index the victim type and perspective victim square; sliders
    additionally index the perspective attacker square.
    """
    if perspective is None:
        perspective = board.turn
    if not board.occupied_co[chess.WHITE] or not board.occupied_co[chess.BLACK]:
        return []
    base = INPUT_UNITS + king_bucket_for(board, perspective) * THREAT_BUCKET_UNITS
    indices: set[int] = set()
    for square, piece in board.piece_map().items():
        victims = attacks_mask(board, square) & board.occupied_co[not piece.color]
        if not victims:
            continue
        attacker_square = perspective_square(square, perspective)
        while victims:
            lsb = victims & -victims
            victim_square = lsb.bit_length() - 1
            victims ^= lsb
            victim = board.piece_at(victim_square)
            victim_type = victim.piece_type - 1
            victim_perspective = perspective_square(victim_square, perspective)
            if piece.piece_type == chess.PAWN:
                offset = victim_type * 64 + victim_perspective
            elif piece.piece_type == chess.KNIGHT:
                offset = 384 + victim_type * 64 + victim_perspective
            elif piece.piece_type == chess.KING:
                offset = 1920 + victim_type * 64 + victim_perspective
            else:
                slider_index = {
                    chess.BISHOP: 0,
                    chess.ROOK: 1,
                    chess.QUEEN: 2,
                }[piece.piece_type]
                offset = 768 + slider_index * 384 + attacker_square * 6 + victim_type
            indices.add(base + offset)
    return sorted(indices)


def halfka_threat_v5_indices(
    board: chess.Board, perspective: chess.Color | None = None
) -> list[int]:
    """Sorted combined v5 indices (group A then group B) for one perspective."""
    if perspective is None:
        perspective = board.turn
    merged = set(halfka_king_bucket_indices_for(board, perspective))
    merged.update(threat_pairs_indices(board, perspective))
    return sorted(merged)[:V5_SPARSE_CAPACITY]


_SLIDER_OFFSET = {
    chess.BISHOP: 768,
    chess.ROOK: 768 + 384,
    chess.QUEEN: 768 + 768,
}
_STRUCT_H = struct.Struct("<H")
_STRUCT_4H = struct.Struct("<4H")
_STRUCT_I = struct.Struct("<i")


def encode_record(board: chess.Board) -> tuple[list[int], list[int], list[int], list[int]]:
    """The four index blocks for one record: A/B for side to move and opponent.

    Computes ``piece_map()`` and ``attacks_mask()`` once per board and projects
    the piece and threat relations into both perspectives in a single pass.
    """
    stm = board.turn
    opponent = not stm
    pieces = board.piece_map()

    stm_kb = king_bucket_for(board, stm)
    opp_kb = king_bucket_for(board, opponent)
    stm_a_base = stm_kb * 768
    opp_a_base = opp_kb * 768
    stm_xor = 56 if stm == chess.BLACK else 0
    opp_xor = 56 if opponent == chess.BLACK else 0

    a_stm: list[int] = []
    a_opp: list[int] = []
    for sq, piece in pieces.items():
        pt = piece.piece_type
        if piece.color == stm:
            a_stm.append(stm_a_base + (pt - 1) * 64 + (sq ^ stm_xor))
            a_opp.append(opp_a_base + (pt + 5) * 64 + (sq ^ opp_xor))
        else:
            a_stm.append(stm_a_base + (pt + 5) * 64 + (sq ^ stm_xor))
            a_opp.append(opp_a_base + (pt - 1) * 64 + (sq ^ opp_xor))
    a_stm.sort()
    a_opp.sort()

    occ_w = board.occupied_co[chess.WHITE]
    occ_b = board.occupied_co[chess.BLACK]
    if not occ_w or not occ_b:
        return a_stm, [], a_opp, []

    stm_b_base = INPUT_UNITS + stm_kb * THREAT_BUCKET_UNITS
    opp_b_base = INPUT_UNITS + opp_kb * THREAT_BUCKET_UNITS
    b_stm_set: set[int] = set()
    b_opp_set: set[int] = set()
    slider_off = _SLIDER_OFFSET
    for sq, piece in pieces.items():
        victims = board.attacks_mask(sq) & (occ_b if piece.color == chess.WHITE else occ_w)
        if not victims:
            continue
        pt = piece.piece_type
        att_stm = sq ^ stm_xor
        att_opp = sq ^ opp_xor
        if pt == chess.PAWN:
            non_slider_base = 0
            s_base = -1
        elif pt == chess.KNIGHT:
            non_slider_base = 384
            s_base = -1
        elif pt == chess.KING:
            non_slider_base = 1920
            s_base = -1
        else:
            non_slider_base = -1
            s_base = slider_off[pt]
        while victims:
            lsb = victims & -victims
            v_sq = lsb.bit_length() - 1
            victims ^= lsb
            v_type = pieces[v_sq].piece_type - 1
            if s_base < 0:
                v_off = non_slider_base + v_type * 64
                b_stm_set.add(stm_b_base + v_off + (v_sq ^ stm_xor))
                b_opp_set.add(opp_b_base + v_off + (v_sq ^ opp_xor))
            else:
                b_stm_set.add(stm_b_base + s_base + att_stm * 6 + v_type)
                b_opp_set.add(opp_b_base + s_base + att_opp * 6 + v_type)

    return a_stm, sorted(b_stm_set), a_opp, sorted(b_opp_set)


def output_bucket(board: chess.Board) -> int:
    """Piece-count output bucket 0..7 (0 also covers more than 32 pieces)."""
    pieces = board.occupied.bit_count()
    if pieces > 32:
        return 0
    return min(7, (32 - pieces) // 4)


def parse_row(raw: bytes) -> tuple[chess.Board, int] | None:
    """Parse one ``FEN;cp;best_move`` line; return None when the row is skipped."""
    line = raw.decode("utf-8-sig", errors="replace").strip()
    if not line:
        return None
    parts = line.split(";")
    if len(parts) < 2:
        return None
    try:
        cp = int(parts[1])
    except ValueError:
        return None
    if abs(cp) > MAX_ABS_CP:
        return None
    try:
        board = chess.Board(parts[0])
    except ValueError:
        return None
    return board, cp


class DatasetEncoder:
    """Streaming, resumable writer for ``koi-dataset-v2``."""

    def __init__(self, output: Path, input_path: Path, version: int = VERSION) -> None:
        if version not in (V1_VERSION, VERSION):
            raise DatasetError(f"unsupported dataset version {version}")
        self.version = version
        self.output = output
        self.input_path = input_path
        self.state_path = output.parent / (output.name + ".state.json")
        self.count_offset = (
            HEADER_BYTES if version == VERSION else header_bytes_v1()) - 8
        self.data_start = HEADER_BYTES if version == VERSION else header_bytes_v1()
        self.state_schema = STATE_SCHEMA if version == VERSION else V1_STATE_SCHEMA
        self.offset = 0
        self.records = 0
        self.data_bytes = 0
        self.handle = None
        self._pending: list[bytes] = []

    @staticmethod
    def _parse_nonneg_int(state: dict, key: str, state_path: Path) -> int:
        value = state.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise DatasetError(
                f"{state_path} has an invalid {key!r} field; delete it to start over"
            )
        return value

    # -- lifecycle ---------------------------------------------------------
    def start(self, resume: bool) -> bool:
        """Open the output. Returns True when the dataset is already complete."""
        if not self.input_path.exists():
            raise DatasetError(f"input corpus not found: {self.input_path}")
        if not self.input_path.is_file():
            raise DatasetError(f"input corpus is not a regular file: {self.input_path}")
        if self.output.is_dir():
            raise DatasetError(f"output path is a directory: {self.output}")
        if self.output.resolve() == self.input_path.resolve() or (
            self.output.exists() and os.path.samefile(self.input_path, self.output)
        ):
            raise DatasetError(
                f"input and output paths must differ: {self.input_path}"
            )
        if self.output.exists():
            if not resume:
                raise DatasetError(f"{self.output} already exists; pass --resume to continue it")
            if not self.state_path.exists():
                log(f"{self.output} is already complete; nothing to do")
                return True
        if self.output.exists() and self.state_path.exists():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError) as error:
                raise DatasetError(
                    f"unable to parse checkpoint {self.state_path}: {error}"
                ) from error
            if not isinstance(state, dict):
                raise DatasetError(f"{self.state_path} must contain a JSON object")
            if state.get("schema") != self.state_schema:
                raise DatasetError(f"{self.state_path} has an unknown schema")
            expected_groups = (
                list(GROUP_FEATURE_SETS) if self.version == VERSION else [FEATURE_SET])
            raw_groups = state.get("groups", ())
            if (
                state.get("input") != str(self.input_path)
                or not isinstance(raw_groups, list)
                or raw_groups != expected_groups
            ):
                raise DatasetError(
                    f"{self.state_path} belongs to a different input; delete it to start over"
                )
            data_bytes = self._parse_nonneg_int(state, "data_bytes", self.state_path)
            offset = self._parse_nonneg_int(state, "offset", self.state_path)
            records = self._parse_nonneg_int(state, "records", self.state_path)
            expected = self.data_start + data_bytes
            actual = self.output.stat().st_size
            if actual != expected:
                raise DatasetError(
                    f"partial dataset is {actual} bytes but the checkpoint expects {expected}; "
                    "delete it to start over"
                )
            self.offset = offset
            self.records = records
            self.data_bytes = data_bytes
            self.handle = self.output.open("r+b")
            self.handle.seek(0, os.SEEK_END)
            log(f"resume: {self.records} records checkpointed at input offset {self.offset}")
        else:
            if self.state_path.exists():
                log(f"ignoring stale checkpoint {self.state_path}")
                self.state_path.unlink()
            self.output.parent.mkdir(parents=True, exist_ok=True)
            self.handle = self.output.open("w+b")
            if self.version == VERSION:
                self.handle.write(struct.pack("<8sIH", MAGIC, VERSION, len(GROUP_FEATURE_SETS)))
                for name in GROUP_FEATURE_SETS:
                    encoded = name.encode("utf-8")
                    self.handle.write(struct.pack("<H", len(encoded)))
                    self.handle.write(encoded)
            else:
                self.handle.write(struct.pack("<8sIH", MAGIC, V1_VERSION, len(FEATURE_SET_BYTES)))
                self.handle.write(FEATURE_SET_BYTES)
            self.handle.write(struct.pack("<Q", 0))
            self.handle.flush()
            log(f"created {self.output}")
        self._save_state()
        return False

    def close(self) -> None:
        if self.handle is not None:
            try:
                self.handle.close()
            finally:
                self.handle = None

    # -- writing -----------------------------------------------------------
    def add(self, groups: tuple[list[int], list[int], list[int], list[int]], cp: int) -> None:
        if self.version == V1_VERSION:
            block = groups[0]
            n = len(block)
            if n > SPARSE_CAPACITY:
                raise DatasetError(
                    f"group A record has {n} active features; "
                    f"capacity is {SPARSE_CAPACITY}"
                )
            record = struct.pack(f"<H{n}Hi", n, *block, cp)
            self._pending.append(record)
            self.records += 1
            self.data_bytes += len(record)
            if len(self._pending) >= FLUSH_RECORDS:
                self._flush()
            return
        c0, c1, c2, c3 = len(groups[0]), len(groups[1]), len(groups[2]), len(groups[3])
        if c0 > SPARSE_CAPACITY or c2 > SPARSE_CAPACITY:
            raise DatasetError(
                f"group A record has {max(c0, c2)} active features; "
                f"capacity is {SPARSE_CAPACITY}"
            )
        if c1 > THREAT_SPARSE_CAPACITY or c3 > THREAT_SPARSE_CAPACITY:
            raise DatasetError(
                f"group B record has {max(c1, c3)} active features; "
                f"capacity is {THREAT_SPARSE_CAPACITY}"
            )
        total = c0 + c1 + c2 + c3
        record = struct.pack(
            f"<4H{total}Hi", c0, c1, c2, c3, *groups[0], *groups[1], *groups[2], *groups[3], cp
        )
        self._pending.append(record)
        self.records += 1
        self.data_bytes += len(record)
        if len(self._pending) >= FLUSH_RECORDS:
            self._flush()

    def run(self, limit: int, progress_every: int) -> int:
        if not self.input_path.exists():
            raise DatasetError(f"input corpus not found: {self.input_path}")
        processed = 0
        with self.input_path.open("rb") as source:
            source.seek(self.offset)
            while True:
                if limit and processed >= limit:
                    self._flush()
                    log(
                        f"checkpointed {self.records} records at input offset {self.offset}; "
                        "rerun with --resume to continue"
                    )
                    return 0
                raw = source.readline()
                if not raw:
                    break
                self.offset = source.tell()
                parsed = parse_row(raw)
                if parsed is None:
                    continue
                board, cp = parsed
                self.add(encode_record(board), cp)
                processed += 1
                if progress_every and self.records % progress_every == 0:
                    self._flush()
                    log(f"encoded {self.records} records")
        self._finalize()
        return 0

    def _flush(self) -> None:
        if self._pending:
            self.handle.write(b"".join(self._pending))
            self._pending.clear()
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self._save_state()

    def _save_state(self) -> None:
        state = {
            "schema": self.state_schema,
            "input": str(self.input_path),
            "groups": (list(GROUP_FEATURE_SETS) if self.version == VERSION
                       else [FEATURE_SET]),
            "offset": self.offset,
            "records": self.records,
            "data_bytes": self.data_bytes,
        }
        payload = json.dumps(state, indent=2) + "\n"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.state_path.parent,
                prefix=f".{self.state_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(payload)
                handle.flush()
            os.replace(tmp_path, self.state_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _finalize(self) -> None:
        self._flush()
        self.handle.seek(self.count_offset)
        self.handle.write(struct.pack("<Q", self.records))
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.close()
        self.state_path.unlink(missing_ok=True)
        log(f"wrote {self.output} ({self.records} records, {self.output.stat().st_size} bytes)")

    # -- inspection --------------------------------------------------------
    @staticmethod
    def read_header_bytes(data: bytes) -> dict:
        magic, version = struct.unpack_from("<8sI", data, 0)
        if magic != MAGIC:
            raise struct.error(f"invalid dataset magic {magic!r}")
        if version == 1:
            feature_length = struct.unpack_from("<H", data, 12)[0]
            if len(data) < 14 + feature_length + 8:
                raise struct.error("truncated dataset v1 header")
            feature_set = data[14 : 14 + feature_length].decode("utf-8", errors="replace")
            count = struct.unpack_from("<Q", data, 14 + feature_length)[0]
            return {
                "magic": magic.decode("ascii", errors="replace"),
                "version": version,
                "feature_set": feature_set,
                "records": count,
            }
        if version == 2:
            group_count = struct.unpack_from("<H", data, 12)[0]
            offset = 14
            groups = []
            for _ in range(group_count):
                length = struct.unpack_from("<H", data, offset)[0]
                offset += 2
                if len(data) < offset + length:
                    raise struct.error("truncated dataset v2 group name")
                groups.append(data[offset : offset + length].decode("utf-8", errors="replace"))
                offset += length
            count = struct.unpack_from("<Q", data, offset)[0]
            return {
                "magic": magic.decode("ascii", errors="replace"),
                "version": version,
                "groups": groups,
                "records": count,
            }
        raise struct.error(f"unsupported dataset version {version}")

    @staticmethod
    def read_header(path: Path) -> dict:
        with path.open("rb") as handle:
            # Read only the fixed prefix + group table instead of buffering multi-GB payloads.
            prefix = handle.read(4096)
            return DatasetEncoder.read_header_bytes(prefix)


def encode_command(args: argparse.Namespace) -> int:
    encoder = DatasetEncoder(args.output, args.input, args.version)
    try:
        if encoder.start(args.resume):
            return 0
        return encoder.run(args.limit, args.progress_every)
    except (DatasetError, OSError) as error:
        print(f"koi_dataset.py: {error}", file=sys.stderr)
        return 2
    finally:
        encoder.close()


def info_command(path: Path) -> int:
    if not path.exists():
        print(f"koi_dataset.py: dataset not found: {path}", file=sys.stderr)
        return 2
    if not path.is_file():
        print(f"koi_dataset.py: dataset is not a regular file: {path}", file=sys.stderr)
        return 2
    try:
        header = DatasetEncoder.read_header(path)
    except (OSError, struct.error) as error:
        print(f"koi_dataset.py: {error}", file=sys.stderr)
        return 2
    state_path = path.parent / (path.name + ".state.json")
    header.update(
        {
            "path": str(path),
            "bytes": path.stat().st_size,
            "complete": not state_path.exists(),
        }
    )
    print(json.dumps(header, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    encode = subparsers.add_parser("encode", help="encode a FEN;cp;best_move corpus")
    encode.add_argument("--input", type=Path, required=True)
    encode.add_argument("--output", type=Path, required=True)
    encode.add_argument("--resume", action="store_true", help="continue a checkpointed dataset")
    encode.add_argument(
        "--limit",
        type=int,
        default=0,
        help="stop after N new records and keep the checkpoint (0 encodes everything)",
    )
    encode.add_argument("--progress-every", type=int, default=100000)
    encode.add_argument(
        "--version",
        type=int,
        choices=(1, 2),
        default=2,
        help="dataset schema to write (2 = halfka + threat groups for the v5/v6 "
             "trainers; 1 = halfka only for the v4 trainer)",
    )
    info = subparsers.add_parser("info", help="print the header of an encoded dataset")
    info.add_argument("--input", type=Path, required=True)
    return parser


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        return info_command(args.input)
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if args.progress_every < 0:
        parser.error("--progress-every must be >= 0")
    return encode_command(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
