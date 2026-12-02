#!/usr/bin/env python3
"""Extract PGN positions and compare Koi moves with a Stockfish oracle."""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "koi-elo-oracle"
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1
MATE_SCORE_CP = 100000
DEFAULT_MOVETIME_MS = 250
DEFAULT_THREADS = 4
DEFAULT_ENGINE_TIMEOUT_SECONDS = 30
BOOK_DEPTH = 16
BOOK_RANDOM = False
WIN_PROB_SCALE = 0.00368208
CLASSIFICATION_GLYPHS = {
    "brilliant": "!!",
    "great": "!",
    "best": "",
    "excellent": "",
    "good": "",
    "book": "",
    "forced": "",
    "inaccuracy": "?!",
    "mistake": "?",
    "miss": "?",
    "blunder": "??",
}
CLASSIFICATION_NAGS = {
    "brilliant": 3,
    "great": 1,
    "best": None,
    "excellent": None,
    "good": None,
    "book": None,
    "forced": 7,
    "inaccuracy": 6,
    "mistake": 2,
    "miss": 2,
    "blunder": 4,
}
ENGINE_VERSION_RE = re.compile(r"\b(?:v)?(\d+(?:\.\d+)+(?:[-+._A-Za-z0-9]*)?)\b")
UCI_MOVE_RE = re.compile(r"^(?:[a-h][1-8][a-h][1-8](?:[nbrq])?|0000)$")
BOOK_INFO_RE = re.compile(
    r"^info string book move (?P<move>[a-h][1-8][a-h][1-8][nbrq]?)\s+depth\s+(?P<ply>\d+)\s*$"
)
BESTMOVE_RE = re.compile(
    r"^bestmove\s+(?P<move>\S+)(?:\s+ponder\s+(?P<ponder>\S+))?\s*$"
)
INFO_RE = re.compile(r"^info(?:\s|$)")
SCORE_RE = re.compile(
    r"(?:^|\s)score\s+(?P<type>cp|mate)\s+(?P<value>-?\d+)"
    r"(?:\s+(?P<bound>lowerbound|upperbound))?(?=\s|$)"
)
ANNOTATION_EVAL_RE = re.compile(r"\[%eval\s+(?P<value>[^\]\s]+)\]")
ANNOTATION_CLOCK_RE = re.compile(r"\[%clk\s+(?P<value>[^\]\s]+)\]")


class OracleError(RuntimeError):
    """An actionable error caused by input, configuration, or an engine."""


@dataclass(frozen=True)
class UciScore:
    score_type: str
    value: int
    normalized_cp: int
    root_side: str


@dataclass(frozen=True)
class ParsedInfo:
    score: UciScore
    depth: int | None
    seldepth: int | None
    nodes: int | None
    nps: int | None
    time_ms: int | None
    multipv: int | None
    bound: str | None
    pv: list[str]
    raw: str


@dataclass(frozen=True)
class SearchResult:
    bestmove: str
    ponder: str | None
    elapsed_ms: int
    final_info: ParsedInfo | None
    info_count: int
    book_used: bool
    book_move: str | None
    book_ply: int | None


def normalize_score(score_type: str, value: int, root_side: str) -> int:
    """Normalize a UCI score to centipawns from White's perspective."""

    if root_side not in {"white", "black"}:
        raise ValueError(f"invalid root side: {root_side}")
    if score_type == "cp":
        score_cp = int(value)
    elif score_type == "mate":
        # UCI's zero-distance mate is the side-to-move being mated.
        score_cp = MATE_SCORE_CP if int(value) > 0 else -MATE_SCORE_CP
    else:
        raise ValueError(f"unsupported UCI score type: {score_type}")
    return score_cp if root_side == "white" else -score_cp


def calculate_cpl(root_score_white_cp: int, resulting_score_white_cp: int, moving_side: str) -> int:
    """Return centipawn loss from the side that made the candidate move."""

    if moving_side not in {"white", "black"}:
        raise ValueError(f"invalid moving side: {moving_side}")
    loss = (
        root_score_white_cp - resulting_score_white_cp
        if moving_side == "white"
        else resulting_score_white_cp - root_score_white_cp
    )
    return max(0, int(loss))


def classify_cpl(cpl: int | None) -> str | None:
    """Return the stable forensic band for a derived centipawn loss."""

    if cpl is None:
        return None
    loss = max(0, int(cpl))
    if loss == 0:
        return "best"
    if loss < 50:
        return "good"
    if loss < 100:
        return "inaccuracy"
    if loss < 300:
        return "mistake"
    return "blunder"


def _effective_side_cp(score_cp: int, mate: int | None) -> int:
    if mate is not None:
        clamped = min(abs(int(mate)), 1000)
        return (MATE_SCORE_CP - clamped) if int(mate) > 0 else (-MATE_SCORE_CP + clamped)
    return max(-MATE_SCORE_CP + 1001, min(MATE_SCORE_CP - 1001, int(score_cp)))


def compute_eval_cpl(
    best_cp: int,
    played_cp: int,
    best_mate: int | None = None,
    played_mate: int | None = None,
) -> int:
    """Return non-negative centipawn loss between side-to-move normalized evaluations."""

    return max(0, _effective_side_cp(best_cp, best_mate) - _effective_side_cp(played_cp, played_mate))


def win_probability_from_cp(score_cp: int) -> float:
    """Convert side-to-move centipawns to expected score in [0.0, 1.0]."""

    clamped = max(-10000.0, min(10000.0, float(score_cp)))
    return 1.0 / (1.0 + math.exp(-WIN_PROB_SCALE * clamped))


def win_probability_from_eval(score_cp: int, mate: int | None = None) -> float:
    """Convert a side-to-move score or mate distance into expected win probability."""

    if mate is not None:
        return 1.0 if int(mate) > 0 else 0.0
    return win_probability_from_cp(score_cp)


def move_accuracy_percent(win_prob_before: float, win_prob_after: float) -> float:
    """Return Lichess/CAPS-style move accuracy in [0.0, 100.0] from win-probability drop."""

    raw_before = float(win_prob_before)
    raw_after = float(win_prob_after)
    before = max(0.0, min(1.0, raw_before)) if math.isfinite(raw_before) else 0.5
    after = max(0.0, min(1.0, raw_after)) if math.isfinite(raw_after) else before
    drop = max(0.0, before - after)
    if drop <= 1e-12:
        return 100.0
    raw = 103.1668 * math.exp(-0.04354 * (drop * 100.0)) - 3.1669
    return max(0.0, min(100.0, raw))


def classify_move_annotation(
    best_cp: int,
    played_cp: int,
    *,
    best_mate: int | None = None,
    played_mate: int | None = None,
    second_best_cp: int | None = None,
    second_best_mate: int | None = None,
    legal_move_count: int = 2,
    played_move: str | None = None,
    best_move: str | None = None,
    is_book_move: bool = False,
    is_sacrifice: bool = False,
    is_capture_move: bool = False,
    in_check: bool = False,
    gives_check: bool = False,
) -> str:
    """Classify a move into brilliant/great/best/excellent/good/book/forced/inaccuracy/mistake/miss/blunder."""

    if legal_move_count == 1:
        return "forced"

    cpl = compute_eval_cpl(best_cp, played_cp, best_mate=best_mate, played_mate=played_mate)
    best_wp = win_probability_from_eval(best_cp, best_mate)
    played_wp = win_probability_from_eval(played_cp, played_mate)
    delta_wp = max(0.0, best_wp - played_wp)

    has_winning_mate = best_mate is not None and int(best_mate) > 0
    played_winning_mate = played_mate is not None and int(played_mate) > 0
    played_allows_mate = played_mate is not None and int(played_mate) <= 0

    if (
        is_book_move
        and not played_allows_mate
        and delta_wp < 0.10
        and (not has_winning_mate or played_winning_mate)
    ):
        return "book"

    if has_winning_mate and played_allows_mate:
        return "blunder"
    if has_winning_mate and not played_winning_mate:
        return "blunder" if played_wp < 0.60 else "miss"
    if (
        not played_allows_mate
        and best_wp >= 0.75
        and played_wp >= 0.47
        and delta_wp >= 0.12
        and delta_wp < 0.40
    ):
        return "miss"
    if (
        played_allows_mate
        or (delta_wp >= 0.20 and played_wp < 0.45)
        or delta_wp >= 0.30
        or (not has_winning_mate and best_wp < 0.75 and cpl >= 300)
    ):
        return "blunder"
    if delta_wp >= 0.10 or (cpl >= 100 and delta_wp >= 0.06):
        return "mistake"
    if delta_wp >= 0.05 or (cpl >= 50 and delta_wp >= 0.03):
        return "inaccuracy"

    exact_best = bool(best_move and played_move and played_move == best_move)
    equal_mate_best = (not has_winning_mate) or (
        played_winning_mate and int(played_mate) <= int(best_mate)
    )
    is_top_choice = exact_best or (cpl == 0 and delta_wp <= 0.005 and equal_mate_best)

    has_second = second_best_cp is not None or second_best_mate is not None
    second_wp = (
        win_probability_from_eval(int(second_best_cp or 0), second_best_mate)
        if has_second
        else 0.0
    )
    second_gap_wp = max(0.0, best_wp - second_wp) if has_second else 0.0
    second_is_winning_mate = (
        has_second and second_best_mate is not None and int(second_best_mate) > 0
    )

    forced_defensive_capture = (
        is_capture_move
        and has_second
        and second_wp < 0.25
        and not played_winning_mate
        and not gives_check
        and best_wp < 0.80
    )
    overwhelming_position = (
        has_second and second_wp > 0.80 and not played_winning_mate
    ) or (best_wp > 0.90 and (not played_winning_mate or second_is_winning_mate))

    if (
        is_sacrifice
        and not in_check
        and not forced_defensive_capture
        and not overwhelming_position
        and (is_top_choice or (cpl <= 10 and delta_wp <= 0.015))
        and played_wp >= 0.45
        and (not has_second or second_gap_wp >= 0.025)
    ):
        return "brilliant"

    unique_winning_mate = (
        played_winning_mate and not second_is_winning_mate and second_wp <= 0.92
    )
    if (
        is_top_choice
        and has_second
        and (
            (second_gap_wp >= 0.10 and played_wp >= 0.25 and second_wp <= 0.85)
            or unique_winning_mate
        )
    ):
        return "great"
    if is_top_choice:
        return "best"
    if delta_wp <= 0.02 and (
        cpl <= 25 or (best_wp >= 0.85 and delta_wp <= 0.015 and cpl <= 60)
    ):
        return "excellent"
    return "good"


def annotate_move_eval(
    best_cp: int,
    played_cp: int,
    *,
    best_mate: int | None = None,
    played_mate: int | None = None,
    second_best_cp: int | None = None,
    second_best_mate: int | None = None,
    legal_move_count: int = 2,
    played_move: str | None = None,
    best_move: str | None = None,
    is_book_move: bool = False,
    is_sacrifice: bool = False,
    is_capture_move: bool = False,
    in_check: bool = False,
    gives_check: bool = False,
) -> dict[str, Any]:
    """Return full move annotation metrics (classification, glyph, NAG, CPL, win%, accuracy%)."""

    cpl = compute_eval_cpl(best_cp, played_cp, best_mate=best_mate, played_mate=played_mate)
    wp_before = win_probability_from_eval(best_cp, best_mate)
    wp_after = win_probability_from_eval(played_cp, played_mate)
    accuracy = move_accuracy_percent(wp_before, wp_after)
    annotation = classify_move_annotation(
        best_cp,
        played_cp,
        best_mate=best_mate,
        played_mate=played_mate,
        second_best_cp=second_best_cp,
        second_best_mate=second_best_mate,
        legal_move_count=legal_move_count,
        played_move=played_move,
        best_move=best_move,
        is_book_move=is_book_move,
        is_sacrifice=is_sacrifice,
        is_capture_move=is_capture_move,
        in_check=in_check,
        gives_check=gives_check,
    )
    if annotation in {"book", "forced"}:
        accuracy = 100.0
        if annotation == "forced":
            cpl = 0
    return {
        "annotation": annotation,
        "glyph": CLASSIFICATION_GLYPHS[annotation],
        "nag": CLASSIFICATION_NAGS[annotation],
        "cpl": cpl,
        "win_prob_before": round(wp_before, 4),
        "win_prob_after": round(wp_after, 4),
        "accuracy_percent": round(accuracy, 2),
    }


def format_pgn_move_annotation(
    san: str,
    annotation: str,
    *,
    comment: str = "",
    include_nag: bool = True,
    include_glyph: bool = False,
) -> str:
    """Format one SAN move with optional PGN suffix glyph, NAG ($N), and {comment}."""

    parts = [san]
    if include_glyph:
        glyph = CLASSIFICATION_GLYPHS.get(annotation, "")
        if glyph:
            parts[0] = f"{san}{glyph}"
    if include_nag:
        nag = CLASSIFICATION_NAGS.get(annotation)
        if nag is not None:
            parts.append(f"${nag}")
    if comment:
        sanitized_comment = comment.replace("}", ")")
        parts.append(f"{{{sanitized_comment}}}")
    return " ".join(parts)


def parse_info_line(line: str, root_side: str) -> ParsedInfo | None:
    """Parse a scored UCI info line and ignore non-scored info lines."""

    tokens = line.split()
    if not tokens or tokens[0] != "info" or BOOK_INFO_RE.fullmatch(line):
        return None
    if len(tokens) > 1 and tokens[1] == "string":
        return None

    score_type: str | None = None
    score_value: int | None = None
    bound: str | None = None
    fields: dict[str, int | None] = {
        "depth": None,
        "seldepth": None,
        "nodes": None,
        "nps": None,
        "time": None,
        "multipv": None,
    }
    pv: list[str] = []

    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token == "string":
            break
        if token == "pv":
            pv = tokens[index + 1 :]
            break
        if token == "score" and index + 2 < len(tokens):
            kind = tokens[index + 1]
            if kind in {"cp", "mate"}:
                try:
                    parsed_score = int(tokens[index + 2])
                except ValueError:
                    index += 1
                    continue
                score_type = kind
                score_value = parsed_score
                bound = None
                index += 3
                if index < len(tokens) and tokens[index] in {"lowerbound", "upperbound"}:
                    bound = tokens[index]
                    index += 1
                continue
        if token in fields and index + 1 < len(tokens):
            try:
                fields[token] = int(tokens[index + 1])
                index += 2
                continue
            except ValueError:
                pass
        index += 1

    if score_type is None or score_value is None:
        return None

    return ParsedInfo(
        score=UciScore(
            score_type=score_type,
            value=score_value,
            normalized_cp=normalize_score(score_type, score_value, root_side),
            root_side=root_side,
        ),
        depth=fields["depth"],
        seldepth=fields["seldepth"],
        nodes=fields["nodes"],
        nps=fields["nps"],
        time_ms=fields["time"],
        multipv=fields["multipv"],
        bound=bound,
        pv=pv,
        raw=line,
    )


def parse_book_info_line(line: str) -> tuple[str, int] | None:
    """Parse Koi's book marker without treating it as search info."""

    match = BOOK_INFO_RE.fullmatch(line)
    if match is None:
        return None
    return match.group("move").lower(), int(match.group("ply"))


def parse_bestmove_line(line: str) -> tuple[str, str | None] | None:
    """Parse a coordinate UCI bestmove line, including Stockfish's terminal form."""

    match = BESTMOVE_RE.fullmatch(line)
    if match is None:
        return None
    move = match.group("move").lower()
    ponder = match.group("ponder")
    if move == "(none)":
        move = "0000"
    if not UCI_MOVE_RE.fullmatch(move):
        raise OracleError(f"Invalid UCI bestmove: {line}")
    if ponder is not None:
        ponder = ponder.lower()
        if not UCI_MOVE_RE.fullmatch(ponder):
            raise OracleError(f"Invalid UCI ponder move: {line}")
    return move, ponder


def _load_chess_modules() -> tuple[Any, Any]:
    module_dir = Path(__file__).resolve().parent
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    try:
        import koi_chess
        import koi_chess.pgn
    except ImportError as error:  # pragma: no cover - the package ships in-tree
        raise OracleError(f"koi_chess is unavailable: {error}") from error
    return koi_chess, koi_chess.pgn


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def default_results_directory() -> Path:
    """Return the repository-local directory used for generated reports."""

    return REPOSITORY_ROOT / "artifacts" / "verification"


def default_report_path(stem: str = "elo-oracle") -> Path:
    """Return a unique repository-local report path by default."""

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    return default_results_directory() / f"{stem}-{timestamp}-{os.getpid()}.json"


def _read_pgn(path: Path) -> tuple[str, bytes]:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise OracleError(f"Unable to read PGN file '{path}': {error}") from error
    try:
        return data.decode("utf-8-sig"), data
    except UnicodeDecodeError as error:
        raise OracleError(f"PGN file is not valid UTF-8: '{path}'") from error


def sha256_file(path: Path) -> str:
    """Return a file hash for reproducibility metadata."""

    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise OracleError(f"Unable to hash file '{path}': {error}") from error
    return digest.hexdigest()


def _node_annotations(node: Any) -> dict[str, Any]:
    comment = str(getattr(node, "comment", "") or "").strip()
    annotations: dict[str, Any] = {
        "comment": comment or None,
        "nags": sorted(int(nag) for nag in getattr(node, "nags", set())),
    }
    if comment:
        eval_match = ANNOTATION_EVAL_RE.search(comment)
        clock_match = ANNOTATION_CLOCK_RE.search(comment)
        if eval_match:
            annotations["eval"] = eval_match.group("value")
        if clock_match:
            annotations["clock"] = clock_match.group("value")
    return annotations


def classify_position(chess: Any, board: Any, ply: int) -> dict[str, Any]:
    """Return stable, engine-independent labels for a root position."""

    piece_values = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
        chess.KING: 0,
    }
    pieces = list(board.piece_map().values())
    non_pawn_non_king = sum(
        piece.piece_type not in {chess.PAWN, chess.KING} for piece in pieces
    )
    if ply <= 20:
        phase = "opening"
    elif len(pieces) <= 10 or non_pawn_non_king <= 4:
        phase = "endgame"
    else:
        phase = "middlegame"
    material = {
        "white_cp": sum(
            piece_values[piece.piece_type]
            for piece in pieces
            if piece.color == chess.WHITE
        ),
        "black_cp": sum(
            piece_values[piece.piece_type]
            for piece in pieces
            if piece.color == chess.BLACK
        ),
    }
    return {
        "phase": phase,
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "piece_count": len(pieces),
        "non_pawn_non_king_count": non_pawn_non_king,
        "material": material,
        "in_check": bool(board.is_check()),
        "castling_rights": board.castling_xfen() or "-",
        "en_passant": chess.square_name(board.ep_square) if board.ep_square is not None else None,
    }


def extract_games(pgn_text: str) -> list[dict[str, Any]]:
    """Return every PGN game's mainline positions in source order."""

    chess, pgn_module = _load_chess_modules()
    from io import StringIO

    games: list[dict[str, Any]] = []
    stream = StringIO(pgn_text)
    while True:
        with contextlib.redirect_stderr(io.StringIO()):
            game = pgn_module.read_game(stream)
        if game is None:
            break
        if game.errors:
            details = "; ".join(str(error) for error in game.errors)
            raise OracleError(f"PGN contains parse errors: {details}")

        board = game.board()
        positions: list[dict[str, Any]] = []
        for ply, node in enumerate(game.mainline(), start=1):
            move = node.move
            if move is None:
                raise OracleError(f"PGN mainline contains a missing move at ply {ply}.")
            try:
                san = board.san(move)
            except ValueError as error:
                raise OracleError(f"PGN mainline contains an illegal move at ply {ply}.") from error

            positions.append(
                {
                    "ply": ply,
                    "move_number": board.fullmove_number,
                    "side": "white" if board.turn == chess.WHITE else "black",
                    "fen": board.fen(),
                    "actual_move_uci": move.uci(),
                    "actual_move_san": san,
                    "annotations": _node_annotations(node),
                    "position_classification": classify_position(chess, board, ply),
                }
            )
            board.push(move)

        games.append(
            {
                "game_index": len(games) + 1,
                "headers": dict(game.headers),
                "positions": positions,
            }
        )

    if not games:
        raise OracleError("PGN contains no games.")
    return games


def build_extraction_report(
    pgn_path: Path,
    pgn_text: str,
    games: list[dict[str, Any]],
    movetime_ms: int,
    threads: int,
    pgn_sha256: str | None = None,
) -> dict[str, Any]:
    created_at = _utc_timestamp()
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "mode": "extract-only",
        "created_at": created_at,
        "source": {
            "pgn_path": str(pgn_path),
            "pgn_sha256": pgn_sha256 or hashlib.sha256(pgn_text.encode("utf-8")).hexdigest(),
        },
        "evaluation": {
            "perspective": "white",
            "mate_score_cp": MATE_SCORE_CP,
            "cpl_definition": "max(0, mover_perspective(root_score - resulting_position_score))",
        },
        "hardware": _hardware_metadata(),
        "measurement": _measurement_metadata(
            "extract-only", movetime_ms, threads, book_path=None
        ),
        "requested_limits": {
            "movetime_ms": movetime_ms,
            "threads": threads,
            "speed": 100,
        },
        "engines": {},
        "games": games,
    }


def _json_options(options: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in options.items()}


def _hardware_metadata() -> dict[str, Any]:
    return {
        "os": platform.system() or "unknown",
        "os_release": platform.release() or "unknown",
        "machine": platform.machine() or "unknown",
        "processor": platform.processor() or "unknown",
        "cpu_count": max(1, int(os.cpu_count() or 1)),
        "python_version": platform.python_version(),
    }


def _measurement_metadata(
    mode: str, movetime_ms: int, threads: int, book_path: Path | None
) -> dict[str, Any]:
    book_active = book_path is not None or mode == "book-audit"
    return {
        "network": {
            "enabled": False,
            "state": "disabled",
            "reason": "measurement tools launch only local subprocesses",
        },
        "book": {
            "enabled": book_active,
            "state": "active" if book_active else "disabled",
            "path": str(book_path) if book_path is not None else None,
            "random": BOOK_RANDOM,
        },
        "tablebase": {
            "enabled": False,
            "state": "disabled",
            "path": None,
        },
        "time_control": {
            "kind": "movetime",
            "movetime_ms": int(movetime_ms),
            "threads": int(threads),
            "speed": 100,
        },
    }


class UciEngine:
    """Small line-oriented UCI client with shell-free process handling."""

    def __init__(
        self,
        path: Path,
        label: str,
        *,
        extra_env: dict[str, str] | None = None,
    ):
        self.path = path
        self.label = label
        self.extra_env = dict(extra_env) if extra_env else None
        self.process: subprocess.Popen[str] | None = None
        self._stdout_queue: "queue.Queue[str | None]" = queue.Queue()
        self._stderr_lines: list[str] = []
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self.handshake_lines: list[str] = []
        self.option_lines: list[str] = []
        self.id_name: str | None = None
        self.id_author: str | None = None

    def __enter__(self) -> "UciEngine":
        self.start()
        return self

    def __exit__(self, _exception_type: Any, _exception: Any, _traceback: Any) -> None:
        self.close()

    def start(self) -> None:
        if self.process is not None:
            return
        popen_kwargs: dict[str, Any] = {
            "args": [str(self.path)],
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if self.extra_env:
            env = os.environ.copy()
            env.update(self.extra_env)
            popen_kwargs["env"] = env
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.process = subprocess.Popen(**popen_kwargs)
        except OSError as error:
            raise OracleError(
                f"Unable to start {self.label} executable '{self.path}': {error}"
            ) from error

        assert self.process.stdout is not None
        assert self.process.stderr is not None
        self._stdout_thread = threading.Thread(target=self._pump_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

        try:
            self._send("uci")
            while True:
                line = self._read_line("uciok")
                self.handshake_lines.append(line)
                if line == "uciok":
                    break
                if line.startswith("id name ") and len(line) > 8:
                    self.id_name = line[8:].strip()
                elif line.startswith("id author ") and len(line) > 10:
                    self.id_author = line[10:].strip()
                elif line.startswith("option "):
                    self.option_lines.append(line)
            self._wait_ready()
        except Exception:
            self.close()
            raise

    def _pump_stdout(self) -> None:
        assert self.process is not None
        assert self.process.stdout is not None
        for line in iter(self.process.stdout.readline, ""):
            self._stdout_queue.put(line.rstrip("\r\n"))
        self._stdout_queue.put(None)

    def _pump_stderr(self) -> None:
        assert self.process is not None
        assert self.process.stderr is not None
        for line in iter(self.process.stderr.readline, ""):
            self._stderr_lines.append(line.rstrip("\r\n"))

    def _read_line(self, description: str, timeout_seconds: float | None = None) -> str:
        timeout = (
            DEFAULT_ENGINE_TIMEOUT_SECONDS
            if timeout_seconds is None
            else max(0.001, float(timeout_seconds))
        )
        try:
            line = self._stdout_queue.get(timeout=timeout)
        except queue.Empty as error:
            raise OracleError(
                f"Timed out waiting for {self.label} {description} from '{self.path}'."
            ) from error
        if line is None:
            exit_code = self.process.poll() if self.process is not None else None
            stderr = " | ".join(self._stderr_lines[-3:])
            detail = f" stderr: {stderr}" if stderr else ""
            raise OracleError(
                f"{self.label} closed stdout while waiting for {description} "
                f"(exit code {exit_code}).{detail}"
            )
        return line

    def _send(self, command: str) -> None:
        if self.process is None or self.process.poll() is not None:
            raise OracleError(f"{self.label} exited before command '{command}'.")
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
        except OSError as error:
            raise OracleError(f"Unable to send '{command}' to {self.label}: {error}") from error

    def _wait_ready(self) -> None:
        self._send("isready")
        while True:
            if self._read_line("readyok") == "readyok":
                return

    @staticmethod
    def _format_option_value(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    def _set_options(self, options: dict[str, Any]) -> None:
        for name, value in options.items():
            self._send(
                f"setoption name {name} value {self._format_option_value(value)}"
            )

    def search(
        self,
        fen: str,
        root_side: str,
        movetime_ms: int,
        options: dict[str, Any],
        require_score: bool,
    ) -> SearchResult:
        self._set_options(options)
        self._wait_ready()
        self._send(f"position fen {fen}")
        started = time.perf_counter()
        self._send(f"go movetime {movetime_ms}")

        infos: list[ParsedInfo] = []
        book_used = False
        book_move: str | None = None
        book_ply: int | None = None
        bestmove: str | None = None
        ponder: str | None = None
        read_timeout = max(DEFAULT_ENGINE_TIMEOUT_SECONDS, (max(0, int(movetime_ms)) / 1000.0) + 30.0)
        while bestmove is None:
            line = self._read_line("bestmove", timeout_seconds=read_timeout)
            book_marker = parse_book_info_line(line)
            if book_marker is not None:
                if book_used:
                    raise OracleError(
                        f"{self.label} emitted more than one book marker for FEN '{fen}'."
                    )
                book_used = True
                book_move, book_ply = book_marker
                continue
            info = parse_info_line(line, root_side)
            if info is not None:
                infos.append(info)
                continue
            parsed_bestmove = parse_bestmove_line(line)
            if parsed_bestmove is None:
                # UCI permits other informational lines. They are deliberately
                # ignored instead of being treated as engine search data.
                continue
            bestmove, ponder = parsed_bestmove

        elapsed_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        final_info = infos[-1] if infos else None
        if require_score and final_info is None:
            raise OracleError(
                f"{self.label} did not emit a scored UCI info line before bestmove for FEN '{fen}'."
            )
        return SearchResult(
            bestmove=bestmove,
            ponder=ponder,
            elapsed_ms=elapsed_ms,
            final_info=final_info,
            info_count=len(infos),
            book_used=book_used,
            book_move=book_move,
            book_ply=book_ply,
        )

    @staticmethod
    def _version_from_identity(identity: str | None) -> str:
        if not identity:
            return "unknown"
        match = ENGINE_VERSION_RE.search(identity)
        return match.group(1) if match else "unknown"

    def metadata(self, options: dict[str, Any]) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "engine_id": self.id_name or "unknown",
            "identity": {
                "name": self.id_name or "unknown",
                "author": self.id_author,
            },
            "version": self._version_from_identity(self.id_name),
            "hashes": {
                "executable_sha256": sha256_file(self.path),
            },
            "options": _json_options(options),
            "uci_handshake": list(self.handshake_lines),
            "advertised_options": list(self.option_lines),
        }

    def close(self) -> None:
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            try:
                self._send("quit")
            except OracleError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for reader in (self._stdout_thread, self._stderr_thread):
            if reader is not None and reader.is_alive():
                reader.join(timeout=1.0)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        self._stdout_thread = None
        self._stderr_thread = None
        self.process = None


def _resolve_file(raw_path: Path | None, label: str, option: str) -> Path:
    if raw_path is None:
        raise OracleError(f"{label} requires {option}.")
    try:
        resolved = raw_path.expanduser().resolve(strict=True)
    except OSError as error:
        raise OracleError(f"{label} file is missing: '{raw_path}'.") from error
    if not resolved.is_file():
        raise OracleError(f"{label} file is missing: '{raw_path}'.")
    return resolved


def _resolve_engine_paths(
    koi_raw: Path | None, stockfish_raw: Path | None, mode: str
) -> tuple[Path, Path]:
    missing: list[str] = []
    if koi_raw is None:
        missing.append("--koi <koi.exe>")
    if stockfish_raw is None:
        missing.append("--stockfish <stockfish.exe>")
    if missing:
        raise OracleError(f"{mode} requires " + " and ".join(missing) + ".")
    return (
        _resolve_file(koi_raw, "Koi executable", "--koi <koi.exe>"),
        _resolve_file(stockfish_raw, "Stockfish executable", "--stockfish <stockfish.exe>"),
    )


def _side_from_fen(fen: str) -> str:
    fields = fen.split()
    if len(fields) < 2 or fields[1] not in {"w", "b"}:
        raise OracleError(f"Position FEN has no valid side-to-move field: '{fen}'.")
    return "white" if fields[1] == "w" else "black"


def _child_position(
    chess: Any, fen: str, move_uci: str, description: str
) -> tuple[str, str]:
    if not UCI_MOVE_RE.fullmatch(move_uci):
        raise OracleError(f"{description} returned an invalid UCI move '{move_uci}'.")
    try:
        board = chess.Board(fen)
        move = chess.Move.from_uci(move_uci)
    except ValueError as error:
        raise OracleError(f"{description} returned move '{move_uci}' for invalid FEN '{fen}'.") from error
    if not board.is_legal(move):
        raise OracleError(f"{description} returned illegal move '{move_uci}' for FEN '{fen}'.")
    san = board.san(move)
    board.push(move)
    return board.fen(), san


def _score_dict(score: UciScore | None) -> dict[str, Any] | None:
    if score is None:
        return None
    return {
        "type": score.score_type,
        "value": score.value,
        "normalized_cp": score.normalized_cp,
        "perspective": "white",
        "root_side": score.root_side,
        "mate_score_cp": MATE_SCORE_CP,
        "mate_distance": score.value if score.score_type == "mate" else None,
        "normalization": "mate scores are mapped to +/-100000 cp before white-perspective conversion",
    }


def _result_dict(result: SearchResult, include_book: bool = False) -> dict[str, Any]:
    info = result.final_info
    data: dict[str, Any] = {
        "bestmove": result.bestmove,
        "ponder": result.ponder,
        "elapsed_ms": result.elapsed_ms,
        "info_count": result.info_count,
        "score": _score_dict(info.score if info else None),
        "depth": info.depth if info else None,
        "seldepth": info.seldepth if info else None,
        "nodes": info.nodes if info else None,
        "nps": info.nps if info else None,
        "engine_time_ms": info.time_ms if info else None,
        "pv": list(info.pv) if info else [],
    }
    if include_book:
        data.update(
            {
                "book_used": result.book_used,
                "book_move": result.book_move,
                "book_ply": result.book_ply,
            }
        )
    return data


def _scored_result(result: SearchResult, label: str) -> UciScore:
    if result.final_info is None:
        raise OracleError(f"{label} did not produce a score.")
    return result.final_info.score


def _metric_summary(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean_cpl": None,
            "p95_cpl": None,
            "blunders_at_least_100_cp": 0,
        }
    sorted_values = sorted(int(value) for value in values)
    p95_index = min(
        len(sorted_values) - 1,
        max(0, math.ceil(0.95 * len(sorted_values)) - 1),
    )
    return {
        "count": len(sorted_values),
        "mean_cpl": round(sum(sorted_values) / len(sorted_values), 2),
        "p95_cpl": sorted_values[p95_index],
        "blunders_at_least_100_cp": sum(value >= 100 for value in sorted_values),
    }


def _report_header(
    mode: str,
    pgn_path: Path,
    pgn_sha256: str,
    started_at: str,
    finished_at: str,
    movetime_ms: int,
    threads: int,
    engines: dict[str, Any],
    book_path: Path | None = None,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "created_at": started_at,
        "started_at": started_at,
        "finished_at": finished_at,
        "source": {
            "pgn_path": str(pgn_path),
            "pgn_sha256": pgn_sha256,
        },
        "evaluation": {
            "perspective": "white",
            "mate_score_cp": MATE_SCORE_CP,
            "cpl_definition": "max(0, mover_perspective(root_score - resulting_position_score))",
        },
        "hardware": _hardware_metadata(),
        "measurement": _measurement_metadata(mode, movetime_ms, threads, book_path),
        "requested_limits": {
            "movetime_ms": movetime_ms,
            "threads": threads,
            "speed": 100,
            "koi_go": f"go movetime {movetime_ms}",
            "stockfish_go": f"go movetime {movetime_ms}",
        },
        "engines": engines,
    }


def _position_record(position: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(position)


def run_search_analysis(
    games: list[dict[str, Any]],
    pgn_path: Path,
    pgn_sha256: str,
    koi_path: Path,
    stockfish_path: Path,
    movetime_ms: int,
    threads: int,
    koi_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    chess, _pgn_module = _load_chess_modules()
    started_at = _utc_timestamp()
    koi_options: dict[str, Any] = {
        "OwnBook": False,
        "Threads": threads,
        "Speed": 100,
    }
    stockfish_options: dict[str, Any] = {"Threads": threads}
    result_games: list[dict[str, Any]] = []
    actual_cpls: list[int] = []
    koi_cpls: list[int] = []

    with UciEngine(koi_path, "Koi", extra_env=koi_env) as koi, UciEngine(stockfish_path, "Stockfish") as stockfish:
        for game in games:
            result_positions: list[dict[str, Any]] = []
            for position in game["positions"]:
                fen = position["fen"]
                root_side = _side_from_fen(fen)
                if root_side != position["side"]:
                    raise OracleError(
                        f"Extracted side '{position['side']}' disagrees with FEN side '{root_side}' at ply {position['ply']}."
                    )

                koi_result = koi.search(
                    fen, root_side, movetime_ms, koi_options, require_score=False
                )
                koi_child_fen, koi_san = _child_position(
                    chess, fen, koi_result.bestmove, "Koi"
                )
                root_result = stockfish.search(
                    fen, root_side, movetime_ms, stockfish_options, require_score=True
                )
                actual_child_fen, actual_san = _child_position(
                    chess, fen, position["actual_move_uci"], "PGN actual move"
                )
                actual_child_side = _side_from_fen(actual_child_fen)
                koi_child_side = _side_from_fen(koi_child_fen)
                actual_result = stockfish.search(
                    actual_child_fen,
                    actual_child_side,
                    movetime_ms,
                    stockfish_options,
                    require_score=True,
                )
                koi_child_result = stockfish.search(
                    koi_child_fen,
                    koi_child_side,
                    movetime_ms,
                    stockfish_options,
                    require_score=True,
                )

                root_score = _scored_result(root_result, "Stockfish root search")
                actual_score = _scored_result(actual_result, "Stockfish actual-move search")
                koi_score = _scored_result(koi_child_result, "Stockfish Koi-move search")
                moving_side = position["side"]
                actual_cpl = calculate_cpl(
                    root_score.normalized_cp,
                    actual_score.normalized_cp,
                    moving_side,
                )
                koi_cpl = calculate_cpl(
                    root_score.normalized_cp,
                    koi_score.normalized_cp,
                    moving_side,
                )
                actual_cpls.append(actual_cpl)
                koi_cpls.append(koi_cpl)

                def _mover_eval(score: UciScore, is_child: bool) -> tuple[int, int | None]:
                    mover_cp = (
                        score.normalized_cp if moving_side == "white" else -score.normalized_cp
                    )
                    if score.score_type != "mate":
                        return mover_cp, None
                    if not is_child:
                        return mover_cp, score.value
                    return mover_cp, (1 if score.value == 0 else -score.value)

                sf_best_move = (
                    root_result.final_info.pv[0]
                    if root_result.final_info and root_result.final_info.pv
                    else root_result.bestmove
                )
                best_side_cp, best_side_mate = _mover_eval(root_score, False)
                actual_side_cp, actual_side_mate = _mover_eval(actual_score, True)
                koi_side_cp, koi_side_mate = _mover_eval(koi_score, True)
                legal_count = len(chess.Board(fen).legal_moves)

                def _annotation_for(played_move: str, played_cp: int, played_mate: int | None) -> dict[str, Any]:
                    return annotate_move_eval(
                        best_side_cp,
                        played_cp,
                        best_mate=best_side_mate,
                        played_mate=played_mate,
                        legal_move_count=legal_count,
                        played_move=played_move,
                        best_move=sf_best_move,
                    )

                def _candidate_move_entry(
                    move_uci: str,
                    san: str,
                    resulting_fen: str,
                    child_result: SearchResult,
                    cpl: int,
                    annotation: dict[str, Any],
                ) -> dict[str, Any]:
                    return {
                        "uci": move_uci,
                        "san": san,
                        "resulting_fen": resulting_fen,
                        "stockfish_resulting_position": _result_dict(child_result),
                        "cpl": cpl,
                        "classification": classify_cpl(cpl),
                        "annotation": annotation["annotation"],
                        "glyph": annotation["glyph"],
                        "nag": annotation["nag"],
                        "win_prob_before": annotation["win_prob_before"],
                        "win_prob_after": annotation["win_prob_after"],
                        "accuracy_percent": annotation["accuracy_percent"],
                    }
                actual_annotation = _annotation_for(position["actual_move_uci"], actual_side_cp, actual_side_mate)
                koi_annotation = _annotation_for(koi_result.bestmove, koi_side_cp, koi_side_mate)

                record = _position_record(position)
                record["search"] = {
                    "koi_search": _result_dict(koi_result),
                    "stockfish_root": _result_dict(root_result),
                    "actual_game_move": _candidate_move_entry(
                        position["actual_move_uci"], actual_san, actual_child_fen,
                        actual_result, actual_cpl, actual_annotation,
                    ),
                    "koi_suggested_move": _candidate_move_entry(
                        koi_result.bestmove, koi_san, koi_child_fen,
                        koi_child_result, koi_cpl, koi_annotation,
                    ),
                    "timings_ms": {
                        "koi_search": koi_result.elapsed_ms,
                        "stockfish_root": root_result.elapsed_ms,
                        "stockfish_actual_move": actual_result.elapsed_ms,
                        "stockfish_koi_move": koi_child_result.elapsed_ms,
                    },
                }
                result_positions.append(record)
            result_games.append(
                {
                    "game_index": game["game_index"],
                    "headers": copy.deepcopy(game["headers"]),
                    "positions": result_positions,
                }
            )

        finished_at = _utc_timestamp()
        engines = {
            "koi": koi.metadata(koi_options),
            "stockfish": stockfish.metadata(stockfish_options),
        }

    report = _report_header(
        "analysis",
        pgn_path,
        pgn_sha256,
        started_at,
        finished_at,
        movetime_ms,
        threads,
        engines,
    )
    report["search_metrics"] = {
        "includes_book_hits": False,
        "positions": len(actual_cpls),
        "actual_game_move": _metric_summary(actual_cpls),
        "koi_suggested_move": _metric_summary(koi_cpls),
    }
    report["games"] = result_games
    return report


def run_book_audit(
    games: list[dict[str, Any]],
    pgn_path: Path,
    pgn_sha256: str,
    koi_path: Path,
    stockfish_path: Path,
    book_path: Path,
    movetime_ms: int,
    threads: int,
    koi_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    chess, _pgn_module = _load_chess_modules()
    started_at = _utc_timestamp()
    koi_options: dict[str, Any] = {
        "OwnBook": True,
        "BookFile": str(book_path),
        "BookDepth": BOOK_DEPTH,
        "BookRandom": BOOK_RANDOM,
        "Threads": threads,
        "Speed": 100,
    }
    stockfish_options: dict[str, Any] = {"Threads": threads}
    result_games: list[dict[str, Any]] = []
    book_cpls: list[int] = []
    actual_cpls: list[int] = []
    book_hits = 0

    with UciEngine(koi_path, "Koi", extra_env=koi_env) as koi, UciEngine(stockfish_path, "Stockfish") as stockfish:
        for game in games:
            result_positions: list[dict[str, Any]] = []
            for position in game["positions"]:
                fen = position["fen"]
                root_side = _side_from_fen(fen)
                koi_result = koi.search(
                    fen, root_side, movetime_ms, koi_options, require_score=False
                )
                root_result = stockfish.search(
                    fen, root_side, movetime_ms, stockfish_options, require_score=True
                )
                actual_child_fen, actual_san = _child_position(
                    chess, fen, position["actual_move_uci"], "PGN actual move"
                )
                actual_child_result = stockfish.search(
                    actual_child_fen,
                    _side_from_fen(actual_child_fen),
                    movetime_ms,
                    stockfish_options,
                    require_score=True,
                )
                root_score = _scored_result(root_result, "Stockfish root search")
                actual_score = _scored_result(
                    actual_child_result, "Stockfish actual-move search"
                )
                actual_cpl = calculate_cpl(
                    root_score.normalized_cp,
                    actual_score.normalized_cp,
                    position["side"],
                )
                actual_cpls.append(actual_cpl)

                book_move: str | None = None
                book_ply: int | None = None
                book_san: str | None = None
                book_child_fen: str | None = None
                book_result: SearchResult | None = None
                book_cpl: int | None = None
                if koi_result.book_used:
                    book_hits += 1
                    book_move = koi_result.book_move
                    book_ply = koi_result.book_ply
                    if book_move is None or book_ply is None:
                        raise OracleError(
                            f"Koi reported book_used without a move and ply at game {game['game_index']} ply {position['ply']}."
                        )
                    if koi_result.bestmove != book_move:
                        raise OracleError(
                            f"Koi book marker '{book_move}' disagrees with bestmove '{koi_result.bestmove}'."
                        )
                    book_child_fen, book_san = _child_position(
                        chess, fen, book_move, "Koi book"
                    )
                    book_result = stockfish.search(
                        book_child_fen,
                        _side_from_fen(book_child_fen),
                        movetime_ms,
                        stockfish_options,
                        require_score=True,
                    )
                    book_score = _scored_result(book_result, "Stockfish book-move search")
                    book_cpl = calculate_cpl(
                        root_score.normalized_cp,
                        book_score.normalized_cp,
                        position["side"],
                    )
                    book_cpls.append(book_cpl)

                record = _position_record(position)
                record["book_audit"] = {
                    "book_used": koi_result.book_used,
                    "book_move": book_move,
                    "book_ply": book_ply,
                    "book_move_san": book_san,
                    "stockfish_cpl": book_cpl,
                    "actual_game_move_stockfish_cpl": actual_cpl,
                    "actual_game_move_classification": classify_cpl(actual_cpl),
                    "koi_book_search": _result_dict(koi_result, include_book=True),
                    "stockfish_root": _result_dict(root_result),
                    "timings_ms": {
                        "koi_book_search": koi_result.elapsed_ms,
                        "stockfish_root": root_result.elapsed_ms,
                        "stockfish_actual_move": actual_child_result.elapsed_ms,
                        "stockfish_book_move": book_result.elapsed_ms if book_result else None,
                    },
                }
                if book_result is not None:
                    record["book_audit"]["book_resulting_fen"] = book_child_fen
                    record["book_audit"]["stockfish_book_resulting_position"] = _result_dict(book_result)
                result_positions.append(record)
            result_games.append(
                {
                    "game_index": game["game_index"],
                    "headers": copy.deepcopy(game["headers"]),
                    "positions": result_positions,
                }
            )

        finished_at = _utc_timestamp()
        engines = {
            "koi": koi.metadata(koi_options),
            "stockfish": stockfish.metadata(stockfish_options),
        }

    report = _report_header(
        "book-audit",
        pgn_path,
        pgn_sha256,
        started_at,
        finished_at,
        movetime_ms,
        threads,
        engines,
        book_path=book_path,
    )
    report["search_metrics"] = None
    report["book_audit"] = {
        "includes_search_metrics": False,
        "settings": {
            "OwnBook": True,
            "BookFile": str(book_path),
            "BookDepth": BOOK_DEPTH,
            "BookRandom": BOOK_RANDOM,
        },
        "positions": sum(len(game["positions"]) for game in result_games),
        "book_hits": book_hits,
        "stockfish_cpl": _metric_summary(book_cpls),
        "actual_game_move_stockfish_cpl": _metric_summary(actual_cpls),
    }
    report["games"] = result_games
    return report


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _oracle_threads(value: str) -> int:
    parsed = _positive_int(value)
    if parsed != DEFAULT_THREADS:
        raise argparse.ArgumentTypeError(
            f"must be exactly {DEFAULT_THREADS} for the approved Elo oracle contract"
        )
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", required=True, type=Path, help="input PGN path")
    parser.add_argument("--koi", type=Path, help="Koi UCI executable path")
    parser.add_argument("--stockfish", type=Path, help="Stockfish UCI executable path")
    parser.add_argument(
        "--output",
        type=Path,
        help="output JSON report path (default: repository artifacts/verification)",
    )
    parser.add_argument("--movetime-ms", type=_positive_int, default=DEFAULT_MOVETIME_MS)
    parser.add_argument(
        "--threads",
        type=_oracle_threads,
        default=DEFAULT_THREADS,
        help="oracle thread count; the approved contract requires 4",
    )
    parser.add_argument(
        "--book",
        type=Path,
        help="licensed Polyglot book path; selects book-audit mode",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="extract PGN positions without engines or a book",
    )
    parser.add_argument(
        "--book-audit",
        action="store_true",
        help="run the separate licensed-book audit mode",
    )
    parser.add_argument(
        "--koi-eval-file",
        type=Path,
        default=None,
        help="explicit NNUE network path forwarded to Koi via KOI_NNUE_PATH",
    )
    parser.add_argument(
        "--hce",
        action="store_true",
        help="run Koi with the built-in classical evaluator (KOI_EVALUATOR=hce)",
    )
    return parser


def _resolve_koi_env(
    koi_eval_file: Path | None, hce: bool
) -> dict[str, str] | None:
    if koi_eval_file is not None and hce:
        raise OracleError("--koi-eval-file and --hce cannot be combined")
    if koi_eval_file is not None:
        resolved = _resolve_file(koi_eval_file, "NNUE file", "--koi-eval-file <path.nnue>")
        return {"KOI_NNUE_PATH": str(resolved), "KOI_EVALUATOR": "nnue"}
    if hce:
        return {"KOI_EVALUATOR": "hce"}
    return None


def _write_json(path: Path, report: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as error:
        raise OracleError(f"Unable to write report '{path}': {error}") from error


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.extract_only and args.book_audit:
        raise OracleError("--extract-only and --book-audit cannot be combined")

    pgn_path = _resolve_file(args.pgn, "PGN", "--pgn <game.pgn>")
    pgn_text, pgn_bytes = _read_pgn(pgn_path)
    pgn_sha256 = hashlib.sha256(pgn_bytes).hexdigest()
    games = extract_games(pgn_text)

    output_path = args.output or default_report_path()

    if args.extract_only:
        report = build_extraction_report(
            pgn_path,
            pgn_text,
            games,
            args.movetime_ms,
            args.threads,
            pgn_sha256=pgn_sha256,
        )
    elif args.book_audit or args.book is not None:
        koi_path, stockfish_path = _resolve_engine_paths(
            args.koi, args.stockfish, "book-audit mode"
        )
        book_path = _resolve_file(args.book, "Licensed book", "--book <book.bin>")
        koi_env = _resolve_koi_env(args.koi_eval_file, args.hce)
        report = run_book_audit(
            games,
            pgn_path,
            pgn_sha256,
            koi_path,
            stockfish_path,
            book_path,
            args.movetime_ms,
            args.threads,
            koi_env=koi_env,
        )
    else:
        koi_path, stockfish_path = _resolve_engine_paths(
            args.koi, args.stockfish, "analysis mode"
        )
        koi_env = _resolve_koi_env(args.koi_eval_file, args.hce)
        report = run_search_analysis(
            games,
            pgn_path,
            pgn_sha256,
            koi_path,
            stockfish_path,
            args.movetime_ms,
            args.threads,
            koi_env=koi_env,
        )

    _write_json(output_path, report)
    print(f"report {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OracleError as error:
        print(f"elo_oracle: error: {error}", file=sys.stderr)
        raise SystemExit(2)
