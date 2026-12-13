#!/usr/bin/env python3
"""Run reproducible, paired-opening Koi-versus-anchor Elo measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "koi-rough-elo-estimate-v1"
ANCHOR_SCHEMA = "koi-elo-anchor-manifest-v1"
MATCH_SCHEMA = "koi-uci-match-v2"
KOI_NNUE_MAGIC = b"KOI-NNUE"
KOI_EVALUATOR_MODES = {4: "nnue-v4", 5: "nnue-v5", 6: "nnue-v6", 8: "nnue-v8", 9: "nnue-v9", 10: "nnue-v10", 11: "nnue-v11", 12: "nnue-v12", 13: "nnue-v13", 14: "nnue-v14"}
SCHEDULE_SCHEMA = "koi-elo-schedule-v1"
ALL_ANCHOR_SCHEDULE_SCHEMA = "koi-elo-schedule-v2"
BATCH_GAMES = 64
OPENING_COUNT = 32
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20260906
STOCKFISH_MIN_ELO = 1320
STOCKFISH_MAX_ELO = 3190
LOCAL_ELO_MEASUREMENT_LABEL = "Local Stockfish-equivalent Elo at the recorded hardware, engine versions, options, and time control."
TIMESTAMP_KEYS = frozenset({"timestamp", "created_at", "generated_utc", "started_at", "completed_at"})
ARTIFACT_VOLATILE_KEYS = frozenset({"path", "sha256", "content_sha256", "content_metadata", "metadata", "size", "mtime", "modified_at"})
TERMINAL_TERMINATIONS = frozenset({"checkmate", "stalemate", "rule draw"})
OPENING_LINE_RE = re.compile(r"^(?P<name>[^|#\s]+)\s*\|\s*(?P<moves>[a-h][1-8][a-h][1-8][nbrq]?(?:\s+[a-h][1-8][a-h][1-8][nbrq]?)*?)\s*$")
UCI_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][nbrq]?$")
SETOPTION_RE = re.compile(r"^setoption\s+name\s+(?P<name>.+?)\s+value\s*(?P<value>.*)$", re.IGNORECASE)
RELEVANT_OPTION_NAMES = {
    name.casefold(): name
    for name in (
        "Hash", "Threads", "RandomSeed", "OwnBook", "BookFile", "BookDepth",
        "BookRandom", "EvalFile", "UCI_LimitStrength", "UCI_Elo",
    )
}
BOOLEAN_OPTION_NAMES = frozenset({"OwnBook", "BookRandom", "UCI_LimitStrength"})
INTEGER_OPTION_NAMES = frozenset({"Hash", "Threads", "RandomSeed", "BookDepth", "UCI_Elo"})
STRENGTH_OPTION_NAMES = frozenset({"UCI_LimitStrength", "UCI_Elo"})
OPPONENT_FORBIDDEN_OPTION_NAMES = frozenset({"RandomSeed", "OwnBook", "BookFile", "BookDepth", "BookRandom"})
CONFIGURATION_OPTION_FIELDS = {
    "Hash": "hash_mb",
    "Threads": "threads",
    "RandomSeed": "koi_random_seed",
    "OwnBook": "koi_own_book",
    "BookFile": "koi_book_file",
    "BookDepth": "koi_book_depth",
    "BookRandom": "koi_book_random",
    "EvalFile": "koi_evalfile_path",
    "UCI_LimitStrength": "opponent_limit_strength",
    "UCI_Elo": "opponent_elo",
}


class EloEstimateError(RuntimeError):
    """Raised for an invalid measurement input, harness result, or estimate."""


@dataclass(frozen=True)
class Opening:
    name: str
    moves: tuple[str, ...]


@dataclass(frozen=True)
class Anchor:
    id: str
    path: Path
    rating: int
    rating_source: str
    stockfish_elo: int | None


@dataclass(frozen=True)
class AnchorManifest:
    path: Path
    sha256: str
    stockfish_path: Path
    anchors: tuple[Anchor, ...]


@dataclass(frozen=True)
class KoiEvaluator:
    """An attested Koi NNUE network and its recorded provenance."""

    path: Path
    sha256: str
    size_bytes: int
    container_version: int
    mode: str


@dataclass(frozen=True)
class KoiOptionsJson:
    """Extra Koi options forwarded verbatim to the match harness."""

    path: Path
    sha256: str


@dataclass(frozen=True)
class BatchPlan:
    ordinal: int
    anchor: Anchor
    phase: str
    games: int = BATCH_GAMES
    opening_names: tuple[str, ...] = ()
    pair_id: str = ""


@dataclass(frozen=True)
class MatchGame:
    opening: str
    koi_color: str
    score: float
    result: str


@dataclass(frozen=True)
class RatingFit:
    elo: int | None
    raw_elo: float
    lower_bound: int
    upper_bound: int
    smoothed_scores: dict[int, float]


def _canonical(path: Path) -> Path:
    return path.expanduser().resolve()


def _same_path(left: Path, right: Path) -> bool:
    return os.path.normcase(str(_canonical(left))) == os.path.normcase(str(_canonical(right)))


def _require_file(path: Path, label: str) -> Path:
    resolved = _canonical(path)
    if not resolved.is_file():
        raise EloEstimateError(f"{label} is missing: {resolved}")
    return resolved


def _stream_sha256_and_size(path: Path, label: str) -> tuple[str, int, bytes]:
    hasher = hashlib.sha256()
    size_bytes = 0
    header = bytearray()
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(65536):
                if len(header) < 12:
                    header.extend(chunk[: 12 - len(header)])
                hasher.update(chunk)
                size_bytes += len(chunk)
    except OSError as error:
        raise EloEstimateError(f"{label} is missing or unreadable: {path}") from error
    return hasher.hexdigest(), size_bytes, bytes(header)


def sha256_file(path: Path, label: str = "file") -> str:
    digest, _, _ = _stream_sha256_and_size(_require_file(path, label), label)
    return digest


def parse_opening_corpus(text: str) -> tuple[Opening, ...]:
    openings: list[Opening] = []
    names: set[str] = set()
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = OPENING_LINE_RE.fullmatch(line)
        if match is None:
            raise EloEstimateError(f"invalid opening line {line_number}")
        name = match.group("name")
        if name in names:
            raise EloEstimateError(f"duplicate opening name: {name}")
        names.add(name)
        openings.append(Opening(name, tuple(match.group("moves").lower().split())))
    if len(openings) != OPENING_COUNT:
        raise EloEstimateError(f"opening corpus must contain exactly 32 openings, got {len(openings)}")
    return tuple(openings)


def load_openings(path: Path) -> tuple[Opening, ...]:
    resolved = _require_file(path, "opening corpus")
    try:
        return parse_opening_corpus(resolved.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError as error:
        raise EloEstimateError(f"opening corpus is not UTF-8: {resolved}") from error


def load_koi_evaluator(path: Path) -> KoiEvaluator:
    """Load a Koi NNUE network and derive its attestation mode from the header."""

    resolved = _require_file(path, "Koi EvalFile")
    digest, size_bytes, header = _stream_sha256_and_size(resolved, "Koi EvalFile")
    if len(header) < 12 or header[:8] != KOI_NNUE_MAGIC:
        raise EloEstimateError(f"Koi EvalFile is not a Koi NNUE container: {resolved}")
    version = int.from_bytes(header[8:12], "little")
    mode = KOI_EVALUATOR_MODES.get(version)
    if mode is None:
        raise EloEstimateError(f"Koi EvalFile container version {version} has no evaluator attestation mode: {resolved}")
    return KoiEvaluator(resolved, digest, size_bytes, version, mode)


def load_koi_options_json(path: Path) -> KoiOptionsJson:
    """Validate extra Koi options that the match harness applies and records."""

    resolved = _require_file(path, "Koi options JSON")
    try:
        value = json.loads(resolved.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EloEstimateError(f"invalid Koi options JSON: {resolved}") from error
    if not isinstance(value, Mapping):
        raise EloEstimateError(f"Koi options JSON must contain an object: {resolved}")
    for key in value:
        canonical = RELEVANT_OPTION_NAMES.get(str(key).strip().casefold())
        if canonical == "EvalFile":
            raise EloEstimateError(f"Koi options JSON must not set EvalFile; use --koi-eval-file: {resolved}")
        if canonical in CONFIGURATION_OPTION_FIELDS:
            raise EloEstimateError(f"Koi options JSON must not override {canonical}: {resolved}")
    return KoiOptionsJson(resolved, sha256_file(resolved, "Koi options JSON"))


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EloEstimateError(f"anchor manifest {label} must be a non-empty string")
    return value.strip()


def _require_rating(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise EloEstimateError(f"anchor manifest {label} must be a positive integer")
    return value


def load_anchor_manifest(path: Path, stockfish_path: Path, prior_elo: int) -> AnchorManifest:
    """Load the documented anchor manifest and prove it can bracket the prior."""

    manifest_path = _require_file(path, "anchor manifest")
    requested_stockfish = _require_file(stockfish_path, "Stockfish executable")
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EloEstimateError(f"invalid anchor manifest: {manifest_path}") from error
    if not isinstance(value, Mapping) or value.get("schema") != ANCHOR_SCHEMA:
        raise EloEstimateError(f"anchor manifest schema must be {ANCHOR_SCHEMA}")
    stockfish = value.get("stockfish")
    if not isinstance(stockfish, Mapping):
        raise EloEstimateError("anchor manifest stockfish object is required")
    manifest_stockfish = _require_file(Path(_require_text(stockfish.get("path"), "stockfish.path")), "manifest Stockfish executable")
    if not _same_path(manifest_stockfish, requested_stockfish):
        raise EloEstimateError("--stockfish must match anchor manifest stockfish.path")
    rating_source = _require_text(stockfish.get("rating_source"), "stockfish.rating_source")
    elos = stockfish.get("elos")
    if not isinstance(elos, list) or len(elos) < 2:
        raise EloEstimateError("anchor manifest stockfish.elos must contain at least two ratings")
    stockfish_elos = sorted({_require_rating(elo, "stockfish.elos entry") for elo in elos})
    if len(stockfish_elos) != len(elos) or any(elo < STOCKFISH_MIN_ELO or elo > STOCKFISH_MAX_ELO for elo in stockfish_elos):
        raise EloEstimateError("stockfish.elos must be unique UCI_Elo values in 1320..3190")
    anchors = [Anchor(f"stockfish-{elo}", requested_stockfish, elo, rating_source, elo) for elo in stockfish_elos]
    lower = value.get("lower_anchors", [])
    if lower is None:
        lower = []
    if not isinstance(lower, list):
        raise EloEstimateError("anchor manifest lower_anchors must be a list")
    ids = {anchor.id for anchor in anchors}
    for entry in lower:
        if not isinstance(entry, Mapping):
            raise EloEstimateError("anchor manifest lower_anchors entries must be objects")
        identifier = _require_text(entry.get("id"), "lower_anchors.id")
        rating = _require_rating(entry.get("rating"), "lower_anchors.rating")
        if identifier in ids or rating >= stockfish_elos[0]:
            raise EloEstimateError("lower anchors need unique ids and ratings below the Stockfish floor")
        ids.add(identifier)
        anchors.append(Anchor(identifier, _require_file(Path(_require_text(entry.get("path"), "lower_anchors.path")), "lower anchor executable"), rating, _require_text(entry.get("rating_source"), "lower_anchors.rating_source"), None))
    anchors.sort(key=lambda anchor: (anchor.rating, anchor.id))
    if prior_elo < stockfish_elos[0] and not any(anchor.rating <= prior_elo for anchor in anchors if anchor.stockfish_elo is None):
        raise EloEstimateError("an external lower anchor is required when the Stockfish floor cannot bracket --prior-elo")
    _initial_anchors(tuple(anchors), prior_elo)
    return AnchorManifest(manifest_path, sha256_file(manifest_path, "anchor manifest"), requested_stockfish, tuple(anchors))


def _initial_anchors(anchors: Sequence[Anchor], prior_elo: int) -> tuple[Anchor, Anchor]:
    ordered = tuple(sorted(anchors, key=lambda anchor: (anchor.rating, anchor.id)))
    if len(ordered) < 2:
        raise EloEstimateError("at least two anchors are required")
    for index, anchor in enumerate(ordered):
        if anchor.rating == prior_elo:
            if index == 0:
                return anchor, ordered[1]
            return ordered[index - 1], anchor
        if anchor.rating > prior_elo:
            if index == 0:
                break
            return ordered[index - 1], anchor
    raise EloEstimateError("anchor manifest cannot bracket --prior-elo")


def expected_score(rating: float, anchor_elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((anchor_elo - rating) / 400.0))


def rating_delta_for_score(score: float) -> float:
    if not 0.0 < score < 1.0:
        raise EloEstimateError("logistic score must be strictly between zero and one")
    return 400.0 * math.log10(score / (1.0 - score))


def normalize_result(result: str, koi_color: str) -> float:
    if koi_color not in {"white", "black"}:
        raise EloEstimateError("invalid Koi color")
    white_scores = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
    if result not in white_scores:
        raise EloEstimateError("invalid or incomplete game result")
    return white_scores[result] if koi_color == "white" else 1.0 - white_scores[result]


def _normalize_opening_names(opening_names: Sequence[str] | None) -> tuple[str, ...]:
    if opening_names is None:
        return ()
    normalized = tuple(str(name).strip() for name in opening_names)
    if len(normalized) != OPENING_COUNT or len(set(normalized)) != OPENING_COUNT or any(not name for name in normalized):
        raise EloEstimateError("schedule opening names must contain exactly 32 unique non-empty names")
    return normalized


def plan_schedule(
    anchors: Sequence[Anchor],
    prior_elo: int,
    target_games: int,
    observed_scores: Mapping[int, Sequence[float]] | None = None,
    opening_names: Sequence[str] | None = None,
    include_all_anchors: bool = False,
) -> tuple[BatchPlan, ...]:
    """Plan 64-game paired batches; unobserved dry runs are deterministic."""

    if target_games not in {128, 192, 256, 320}:
        raise EloEstimateError("target games must be exactly one of 128, 192, 256, or 320")
    normalized_openings = _normalize_opening_names(opening_names)
    ordered_anchors = tuple(sorted(anchors, key=lambda anchor: (anchor.rating, anchor.id)))
    if include_all_anchors:
        if target_games < len(ordered_anchors) * BATCH_GAMES:
            raise EloEstimateError("all-anchor calibration requires one initial batch per anchor")
        initial_anchors = ordered_anchors
    else:
        initial_anchors = _initial_anchors(ordered_anchors, prior_elo)
    schedule = [
        BatchPlan(index, anchor, "initial", BATCH_GAMES, normalized_openings, f"batch-{index:02d}")
        for index, anchor in enumerate(initial_anchors, start=1)
    ]
    target = float(prior_elo)
    if observed_scores:
        fit = fit_rating(observed_scores)
        target = float(fit.elo if fit.elo is not None else (fit.lower_bound + fit.upper_bound) / 2.0)
    ordered = tuple(sorted(anchors, key=lambda anchor: (abs(anchor.rating - target), anchor.rating, anchor.id)))
    while len(schedule) * BATCH_GAMES < target_games:
        ordinal = len(schedule) + 1
        schedule.append(
            BatchPlan(
                ordinal,
                ordered[0],
                "adaptive",
                BATCH_GAMES,
                normalized_openings,
                f"batch-{ordinal:02d}",
            )
        )
    return tuple(schedule)


def _schedule_batch_dict(batch: BatchPlan) -> dict[str, Any]:
    if batch.games != BATCH_GAMES:
        raise EloEstimateError("every paired schedule batch must contain exactly 64 games")
    pair_id = batch.pair_id or f"batch-{batch.ordinal:02d}"
    return {
        "ordinal": int(batch.ordinal),
        "pair_id": pair_id,
        "phase": batch.phase,
        "games": int(batch.games),
        "anchor": {
            "id": batch.anchor.id,
            "rating": int(batch.anchor.rating),
            "stockfish_uci_elo": batch.anchor.stockfish_elo,
            "rating_source": batch.anchor.rating_source,
            "path": str(batch.anchor.path),
        },
    }


def build_schedule_manifest(
    schedule: Sequence[BatchPlan],
    *,
    prior_elo: int,
    opening_names: Sequence[str] | None = None,
    run_labels: Sequence[str] = ("before", "after"),
    include_all_anchors: bool = False,
) -> dict[str, Any]:
    """Build a portable paired schedule manifest for before/after runs."""

    batches = tuple(schedule)
    if len(batches) < 2 or sum(batch.games for batch in batches) not in {128, 192, 256, 320}:
        raise EloEstimateError("schedule must contain 128, 192, 256, or 320 games")
    expected_openings = _normalize_opening_names(
        opening_names if opening_names is not None else (batches[0].opening_names or None)
    )
    if len(expected_openings) != OPENING_COUNT:
        raise EloEstimateError("paired schedule export requires exactly 32 opening names")
    if any(batch.opening_names not in {(), expected_openings} for batch in batches):
        raise EloEstimateError("schedule batches do not share one deterministic opening order")
    labels = tuple(str(label).strip() for label in run_labels)
    if labels != ("before", "after") or len(set(labels)) != len(labels):
        raise EloEstimateError("schedule run labels must be exactly before and after")
    if [batch.ordinal for batch in batches] != list(range(1, len(batches) + 1)):
        raise EloEstimateError("schedule batch ordinals must be contiguous")
    initial_batches = tuple(batch for batch in batches if batch.phase == "initial")
    initial_count = len(initial_batches)
    if initial_count < 2 or any(batch.phase != "initial" for batch in batches[:initial_count]) or any(
        batch.phase != "adaptive" for batch in batches[initial_count:]
    ):
        raise EloEstimateError("schedule must begin with initial batches followed by adaptive batches")
    initial_anchor_ids = {batch.anchor.id for batch in initial_batches}
    if len(initial_anchor_ids) != initial_count:
        raise EloEstimateError("initial schedule batches must use unique anchors")
    if include_all_anchors and len(initial_batches) < 2:
        raise EloEstimateError("all-anchor calibration requires one initial batch per anchor")
    schema = ALL_ANCHOR_SCHEDULE_SCHEMA if include_all_anchors else SCHEDULE_SCHEMA
    measurement = {
        "prior_elo": int(prior_elo),
        "target_games": sum(batch.games for batch in batches),
        "initial_games": initial_count * BATCH_GAMES,
        "adaptive_batch_games": BATCH_GAMES,
        "max_games": 320,
    }
    if include_all_anchors:
        measurement.update({"all_anchors": True, "initial_batch_count": initial_count})
    elif initial_count != 2:
        raise EloEstimateError("pair-bracketing schedules must have exactly two initial batches")
    payload: dict[str, Any] = {
        "schema": schema,
        "schema_version": 2 if include_all_anchors else 1,
        "measurement": measurement,
        "pairing": {
            "unit": "one opening played once with Koi White and once with Koi Black",
            "opening_count": OPENING_COUNT,
            "opening_names": list(expected_openings),
            "run_labels": list(labels),
        },
        "batches": [_schedule_batch_dict(batch) for batch in batches],
    }
    payload["schedule_sha256"] = reproducibility_hash(payload)
    return payload


def export_schedule(
    path: Path,
    schedule: Sequence[BatchPlan],
    *,
    prior_elo: int,
    opening_names: Sequence[str] | None = None,
    run_labels: Sequence[str] = ("before", "after"),
    include_all_anchors: bool = False,
) -> dict[str, Any]:
    """Write an external schedule artifact that can be reused for both runs."""

    destination = _output_is_external(path)
    if destination.exists() and destination.is_dir():
        raise EloEstimateError(f"schedule artifact path is a directory: {destination}")
    payload = build_schedule_manifest(
        schedule,
        prior_elo=prior_elo,
        opening_names=opening_names,
        run_labels=run_labels,
        include_all_anchors=include_all_anchors,
    )
    try:
        _write_text_atomic(destination, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    except OSError as error:
        raise EloEstimateError(f"unable to write schedule artifact: {destination}") from error
    return payload


def _validate_schedule_header(
    payload: Any,
    schedule_path: Path,
    anchors: Sequence[Anchor],
    *,
    expected_openings: Sequence[str] | None,
    prior_elo: int | None,
    require_all_anchors: bool,
) -> tuple[bool, int, list[Any], tuple[str, ...]]:
    if not isinstance(payload, Mapping) or payload.get("schema") not in {
        SCHEDULE_SCHEMA,
        ALL_ANCHOR_SCHEDULE_SCHEMA,
    }:
        raise EloEstimateError(
            f"schedule schema must be {SCHEDULE_SCHEMA} or {ALL_ANCHOR_SCHEDULE_SCHEMA}"
        )
    all_anchor_schedule = payload["schema"] == ALL_ANCHOR_SCHEDULE_SCHEMA
    supplied_hash = payload.get("schedule_sha256")
    without_hash = dict(payload)
    without_hash.pop("schedule_sha256", None)
    if supplied_hash != reproducibility_hash(without_hash):
        raise EloEstimateError("schedule reproducibility hash does not match its content")
    measurement = payload.get("measurement")
    pairing = payload.get("pairing")
    raw_batches = payload.get("batches")
    if not isinstance(measurement, Mapping) or not isinstance(pairing, Mapping) or not isinstance(raw_batches, list):
        raise EloEstimateError("schedule artifact is missing measurement, pairing, or batches")
    target_games = measurement.get("target_games")
    if type(target_games) is not int or target_games not in {128, 192, 256, 320}:
        raise EloEstimateError("schedule target_games must be 128, 192, 256, or 320")
    if measurement.get("adaptive_batch_games") != BATCH_GAMES or measurement.get("max_games") != 320:
        raise EloEstimateError("schedule measurement contract is invalid")
    if all_anchor_schedule:
        initial_batch_count = measurement.get("initial_batch_count")
        if (
            measurement.get("all_anchors") is not True
            or type(initial_batch_count) is not int
            or initial_batch_count < 2
            or initial_batch_count > len(anchors)
            or measurement.get("initial_games") != initial_batch_count * BATCH_GAMES
        ):
            raise EloEstimateError("all-anchor schedule measurement contract is invalid")
    else:
        initial_batch_count = 2
        if measurement.get("initial_games") != 128:
            raise EloEstimateError("schedule measurement contract is invalid")
    if require_all_anchors and not all_anchor_schedule:
        raise EloEstimateError("schedule does not include an initial batch for every anchor")
    if len(raw_batches) not in {2, 3, 4, 5} or target_games != len(raw_batches) * BATCH_GAMES:
        raise EloEstimateError("schedule target_games does not match its batches")
    if len(raw_batches) < initial_batch_count:
        raise EloEstimateError("schedule has fewer batches than its initial anchor coverage")
    if pairing.get("opening_count") != OPENING_COUNT:
        raise EloEstimateError("schedule opening_count must be 32")
    stored_prior = measurement.get("prior_elo")
    if type(stored_prior) is not int or (prior_elo is not None and stored_prior != prior_elo):
        raise EloEstimateError("schedule prior Elo does not match the requested run")
    normalized_openings = _normalize_opening_names(pairing.get("opening_names"))
    if expected_openings is not None and normalized_openings != _normalize_opening_names(expected_openings):
        raise EloEstimateError("schedule opening corpus does not match the requested corpus")
    if pairing.get("run_labels") != ["before", "after"]:
        raise EloEstimateError("schedule must declare before and after run labels")
    return all_anchor_schedule, initial_batch_count, raw_batches, normalized_openings


def _parse_schedule_batches(
    raw_batches: Sequence[Any],
    anchors: Sequence[Anchor],
    *,
    all_anchor_schedule: bool,
    initial_batch_count: int,
    normalized_openings: tuple[str, ...],
) -> tuple[BatchPlan, ...]:
    anchor_by_id = {anchor.id: anchor for anchor in anchors}
    if all_anchor_schedule:
        initial_ids = [
            raw_batch.get("anchor", {}).get("id")
            for raw_batch in raw_batches[:initial_batch_count]
            if isinstance(raw_batch, Mapping) and isinstance(raw_batch.get("anchor"), Mapping)
        ]
        if len(initial_ids) != initial_batch_count or len(set(initial_ids)) != initial_batch_count:
            raise EloEstimateError("all-anchor schedule initial batches must use unique anchors")
        if set(initial_ids) != set(anchor_by_id):
            raise EloEstimateError("all-anchor schedule must include every manifest anchor once initially")
    batches: list[BatchPlan] = []
    for index, raw_batch in enumerate(raw_batches, start=1):
        if not isinstance(raw_batch, Mapping) or not isinstance(raw_batch.get("anchor"), Mapping):
            raise EloEstimateError(f"malformed schedule batch {index}")
        raw_anchor = raw_batch["anchor"]
        anchor_id = raw_anchor.get("id")
        anchor = anchor_by_id.get(anchor_id)
        raw_path = raw_anchor.get("path")
        if (
            anchor is None
            or anchor.rating != raw_anchor.get("rating")
            or anchor.stockfish_elo != raw_anchor.get("stockfish_uci_elo")
            or raw_anchor.get("rating_source") != anchor.rating_source
            or not isinstance(raw_path, str)
            or not _same_path(Path(raw_path), anchor.path)
        ):
            raise EloEstimateError(f"schedule anchor does not match the current manifest: {anchor_id}")
        if raw_batch.get("ordinal") != index or raw_batch.get("pair_id") != f"batch-{index:02d}":
            raise EloEstimateError(f"malformed schedule batch identity {index}")
        if raw_batch.get("games") != BATCH_GAMES:
            raise EloEstimateError("schedule batches must contain exactly 64 games")
        expected_phase = "initial" if index <= initial_batch_count else "adaptive"
        if raw_batch.get("phase") != expected_phase:
            raise EloEstimateError(f"malformed schedule phase for batch {index}")
        batches.append(
            BatchPlan(
                index,
                anchor,
                expected_phase,
                BATCH_GAMES,
                normalized_openings,
                f"batch-{index:02d}",
            )
        )
    return tuple(batches)


def import_schedule(
    path: Path,
    anchors: Sequence[Anchor],
    *,
    expected_openings: Sequence[str] | None = None,
    prior_elo: int | None = None,
    require_all_anchors: bool = False,
) -> tuple[BatchPlan, ...]:
    """Load and validate an exported schedule before launching any engines."""

    schedule_path = _require_file(path, "schedule artifact")
    try:
        payload = json.loads(schedule_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EloEstimateError(f"invalid schedule artifact: {schedule_path}") from error
    all_anchor_schedule, initial_batch_count, raw_batches, normalized_openings = (
        _validate_schedule_header(
            payload,
            schedule_path,
            anchors,
            expected_openings=expected_openings,
            prior_elo=prior_elo,
            require_all_anchors=require_all_anchors,
        )
    )
    return _parse_schedule_batches(
        raw_batches,
        anchors,
        all_anchor_schedule=all_anchor_schedule,
        initial_batch_count=initial_batch_count,
        normalized_openings=normalized_openings,
    )


load_schedule = import_schedule


def koi_option_set(mode: str, book: Path | None) -> dict[str, Any]:
    options: dict[str, Any] = {"Hash": 512, "Threads": 4, "OwnBook": False}
    if mode == "no-book":
        if book is not None:
            raise EloEstimateError("--book is only valid with --mode book")
        return options
    if mode != "book" or book is None:
        raise EloEstimateError("--mode book requires --book")
    options.update({"OwnBook": True, "BookFile": str(book), "BookDepth": 16, "BookRandom": False})
    return options


def fit_rating(anchor_scores: Mapping[int, Sequence[float]]) -> RatingFit:
    """Fit a 400-point logistic model using per-anchor Jeffreys smoothing."""

    if len(anchor_scores) < 2:
        raise EloEstimateError("at least two anchors are required to fit Elo")
    rows: list[tuple[int, float, float]] = []
    smoothed: dict[int, float] = {}
    for anchor, scores in anchor_scores.items():
        if type(anchor) is not int or not scores or any(score not in {0.0, 0.5, 1.0} for score in scores):
            raise EloEstimateError("anchor scores must be non-empty chess scores")
        successes = sum(scores) + 0.5
        trials = len(scores) + 1.0
        rows.append((anchor, successes, trials))
        smoothed[anchor] = successes / trials
    rows.sort()
    lower_bound, upper_bound = rows[0][0], rows[-1][0]

    def score_derivative(rating: float) -> float:
        return sum(successes - trials * expected_score(rating, anchor) for anchor, successes, trials in rows)

    low, high = float(lower_bound - 8000), float(upper_bound + 8000)
    for _ in range(160):
        midpoint = (low + high) / 2.0
        if score_derivative(midpoint) > 0:
            low = midpoint
        else:
            high = midpoint
    raw = (low + high) / 2.0
    point = int(round(raw)) if lower_bound <= raw <= upper_bound else None
    return RatingFit(point, raw, lower_bound, upper_bound, smoothed)


def paired_bootstrap(anchor_pairs: Mapping[int, Sequence[tuple[float, float]]], *, seed: int = BOOTSTRAP_SEED, samples: int = BOOTSTRAP_SAMPLES) -> tuple[int, ...]:
    """Resample whole white/black opening pairs, never individual games."""

    if samples != BOOTSTRAP_SAMPLES or len(anchor_pairs) < 2:
        raise EloEstimateError("paired bootstrap requires exactly 2,000 samples and at least two anchors")
    normalized = {anchor: tuple(pairs) for anchor, pairs in anchor_pairs.items()}
    for anchor, pairs in normalized.items():
        if type(anchor) is not int or not pairs or len(pairs) % OPENING_COUNT != 0:
            raise EloEstimateError("paired bootstrap requires complete 32-opening pairs per anchor")
        if any(len(pair) != 2 or any(score not in {0.0, 0.5, 1.0} for score in pair) for pair in pairs):
            raise EloEstimateError("paired bootstrap contains an invalid game score")
    generator = random.Random(seed)
    estimates: list[int] = []
    for _ in range(samples):
        sampled: dict[int, list[float]] = {}
        for anchor, pairs in normalized.items():
            scores: list[float] = []
            for _ in pairs:
                scores.extend(pairs[generator.randrange(len(pairs))])
            sampled[anchor] = scores
        fit = fit_rating(sampled)
        if fit.elo is not None:
            estimates.append(fit.elo)
        else:
            estimates.append(fit.lower_bound if fit.raw_elo < fit.lower_bound else fit.upper_bound)
    return tuple(estimates)


def bootstrap_ci(samples: Sequence[int]) -> tuple[int, int]:
    if len(samples) != BOOTSTRAP_SAMPLES:
        raise EloEstimateError("bootstrap confidence intervals require 2,000 samples")
    ordered = sorted(samples)
    return ordered[49], ordered[1950]


def reproducibility_hash(value: Any) -> str:
    def stable(item: Any, context: str | None = None) -> Any:
        if isinstance(item, Mapping):
            return {
                str(key): stable(nested, "artifact" if context == "artifact" else str(key))
                for key, nested in item.items()
                if key not in TIMESTAMP_KEYS
                and key != "reproducibility_hash"
                and not (context == "artifact" and key in ARTIFACT_VOLATILE_KEYS)
            }
        if isinstance(item, (list, tuple)):
            return [stable(nested, "artifact" if context == "artifacts" else context) for nested in item]
        if isinstance(item, Path):
            return str(item)
        return item
    encoded = json.dumps(stable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _engine_by_label(report: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    engines = report.get("engines")
    if not isinstance(engines, list):
        raise EloEstimateError("malformed engine provenance")
    matches = [engine for engine in engines if isinstance(engine, Mapping) and engine.get("label") == label]
    if len(matches) != 1:
        raise EloEstimateError(f"malformed engine provenance for {label}")
    engine = matches[0]
    if not isinstance(engine.get("name"), str) or not engine["name"].strip() or not isinstance(engine.get("identity"), list) or not engine["identity"] or not isinstance(engine.get("options"), list):
        raise EloEstimateError(f"malformed engine provenance for {label}")
    if engine.get("process_status") != "clean shutdown" or engine.get("exit_code") != 0:
        raise EloEstimateError(f"process failure in {label} provenance")
    return engine


def _canonical_option_value(name: str, value: Any) -> Any:
    if name in BOOLEAN_OPTION_NAMES:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"true", "1"}:
                return True
            if normalized in {"false", "0"}:
                return False
        raise EloEstimateError(f"malformed {name} option value")
    if name in INTEGER_OPTION_NAMES:
        if name == "UCI_Elo" and value is None:
            return None
        if type(value) is int:
            return value
        if isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value.strip()):
            return int(value.strip())
        raise EloEstimateError(f"malformed {name} option value")
    if name == "BookFile":
        if isinstance(value, Path):
            value = str(value)
        if not isinstance(value, str) or not value.strip():
            raise EloEstimateError("malformed BookFile option value")
        return os.path.normcase(os.path.normpath(value.strip()))
    if name == "EvalFile":
        if isinstance(value, Path):
            value = str(value)
        if not isinstance(value, str) or not value.strip():
            raise EloEstimateError("malformed EvalFile option value")
        return os.path.normcase(str(_canonical(Path(value.strip()))))
    raise EloEstimateError(f"unsupported option provenance field: {name}")


def _parse_relevant_options(engine: Mapping[str, Any], label: str) -> dict[str, Any]:
    actual = engine.get("options")
    if not isinstance(actual, list) or any(not isinstance(option, str) for option in actual):
        raise EloEstimateError(f"malformed {label} options")
    parsed: dict[str, Any] = {}
    for option in actual:
        match = SETOPTION_RE.fullmatch(option.strip())
        if match is None:
            continue
        name = RELEVANT_OPTION_NAMES.get(" ".join(match.group("name").split()).casefold())
        if name is None:
            continue
        value = _canonical_option_value(name, match.group("value"))
        if name in parsed and parsed[name] != value:
            raise EloEstimateError(f"conflicting {label} option provenance for {name}")
        parsed[name] = value
    return parsed


def _require_option_values(actual: Mapping[str, Any], expected: Mapping[str, Any], label: str) -> None:
    for name, value in expected.items():
        expected_value = _canonical_option_value(name, value)
        if name not in actual:
            raise EloEstimateError(f"{label} option provenance is missing: {name}")
        if actual[name] != expected_value:
            raise EloEstimateError(f"{label} option provenance does not match {name}")


def _require_configuration_options(configuration: Mapping[str, Any], expected: Mapping[str, Any], label: str) -> None:
    for name, value in expected.items():
        field = CONFIGURATION_OPTION_FIELDS[name]
        if field not in configuration:
            raise EloEstimateError(f"match configuration is missing {field}")
        if _canonical_option_value(name, configuration[field]) != _canonical_option_value(name, value):
            raise EloEstimateError(f"match configuration does not match {label} {name}")


def _opening_sequences(expected_openings: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    if not isinstance(expected_openings, Mapping) or len(expected_openings) != OPENING_COUNT:
        raise EloEstimateError("expected openings are malformed")
    normalized: dict[str, tuple[str, ...]] = {}
    for name, moves in expected_openings.items():
        if not isinstance(name, str) or not name or isinstance(moves, (str, bytes)):
            raise EloEstimateError("expected openings are malformed")
        sequence = tuple(moves)
        if not sequence or any(not isinstance(move, str) or UCI_MOVE_RE.fullmatch(move) is None for move in sequence):
            raise EloEstimateError("expected openings are malformed")
        normalized[name] = sequence
    return normalized


def _require_evaluator_attestation(configuration: Mapping[str, Any], evaluator: KoiEvaluator) -> Mapping[str, Any]:
    """Prove a match report attests the requested Koi EvalFile and mode."""

    if configuration.get("koi_evaluator_mode") != evaluator.mode:
        raise EloEstimateError(f"match evaluator mode does not match {evaluator.mode}")
    reported_path = configuration.get("koi_evalfile_path")
    if not isinstance(reported_path, str) or not _same_path(Path(reported_path), evaluator.path):
        raise EloEstimateError("match EvalFile attestation path does not match the requested network")
    reported_sha256 = configuration.get("koi_evalfile_sha256")
    if not isinstance(reported_sha256, str) or reported_sha256.casefold() != evaluator.sha256:
        raise EloEstimateError("match EvalFile attestation SHA-256 does not match the requested network")
    attestation = configuration.get("koi_evaluator_attestation")
    if not isinstance(attestation, Mapping):
        raise EloEstimateError("match EvalFile attestation is missing")
    rejections = attestation.get("evalfile_rejections")
    if not isinstance(rejections, list) or rejections:
        raise EloEstimateError(f"match EvalFile attestation rejected the requested network: {rejections}")
    confirmation = attestation.get("nnue_enabled_confirmation")
    if not isinstance(confirmation, str) or not confirmation.startswith("info string NNUE enabled from "):
        raise EloEstimateError("match EvalFile attestation is missing the NNUE-enabled confirmation")
    return attestation


def _validate_match_configuration(
    configuration: Any,
    koi_color: str,
    time_control: str | None,
    movetime_ms: int | None,
) -> Mapping[str, Any]:
    if not isinstance(configuration, Mapping):
        raise EloEstimateError("malformed match configuration")
    if configuration.get("koi_color") != koi_color or configuration.get("games_per_position") != 1:
        raise EloEstimateError("match configuration does not match requested paired batch")
    if configuration.get("threads") != 4 or configuration.get("speed") != 100 or configuration.get("hash_mb") != 512:
        raise EloEstimateError("match configuration does not match requested Koi options")
    if time_control is not None:
        if configuration.get("time_control") != time_control or configuration.get("movetime_ms") != 0:
            raise EloEstimateError("match configuration does not match requested time control")
    elif configuration.get("movetime_ms") != movetime_ms:
        raise EloEstimateError("match configuration does not match requested movetime")
    return configuration


def _validate_match_positions(
    positions: Any,
    expected_sequences: Mapping[str, tuple[str, ...]],
) -> None:
    if not isinstance(positions, list) or len(positions) != OPENING_COUNT:
        raise EloEstimateError("malformed positions evidence")
    position_names: list[str] = []
    for position in positions:
        name = position.get("Name") if isinstance(position, Mapping) else None
        if not isinstance(name, str) or not name or "Name" not in position:
            raise EloEstimateError("malformed positions evidence")
        if name not in expected_sequences or position.get("Fen") != "startpos":
            raise EloEstimateError(f"opening position evidence does not match {name}")
        moves = position.get("Moves")
        if not isinstance(moves, list) or tuple(moves) != expected_sequences[name]:
            raise EloEstimateError(f"opening position evidence does not match {name}")
        position_names.append(name)
    if len(set(position_names)) != OPENING_COUNT or set(position_names) != set(expected_sequences):
        raise EloEstimateError("positions evidence must contain each expected opening exactly once")


def _validate_match_engine_provenance(
    report: Mapping[str, Any],
    configuration: Mapping[str, Any],
    anchor: Anchor,
    koi_options: Mapping[str, Any],
    koi_path: Path,
    evaluator: KoiEvaluator | None,
) -> None:
    koi_engine, opponent = _engine_by_label(report, "Koi"), _engine_by_label(report, "Opponent")
    if not _same_path(Path(str(koi_engine.get("path", ""))), koi_path) or not _same_path(Path(str(opponent.get("path", ""))), anchor.path):
        raise EloEstimateError("engine provenance path does not match requested executable")
    koi_actual = _parse_relevant_options(koi_engine, "Koi")
    if STRENGTH_OPTION_NAMES & koi_actual.keys():
        raise EloEstimateError("Koi option provenance must not contain opponent strength settings")
    if evaluator is not None:
        _require_evaluator_attestation(configuration, evaluator)
    koi_expected = dict(koi_options)
    koi_expected.update({"RandomSeed": 1, "BookRandom": False})
    _require_option_values(koi_actual, koi_expected, "Koi")
    _require_configuration_options(configuration, koi_expected, "Koi")
    opponent_actual = _parse_relevant_options(opponent, "Opponent")
    forbidden_opponent_options = OPPONENT_FORBIDDEN_OPTION_NAMES & opponent_actual.keys()
    if forbidden_opponent_options:
        raise EloEstimateError(f"Opponent option provenance contains Koi-only setting: {sorted(forbidden_opponent_options)[0]}")
    opponent_expected: dict[str, Any] = {"Hash": 512, "Threads": 4}
    if anchor.stockfish_elo is not None:
        opponent_expected.update({"UCI_LimitStrength": True, "UCI_Elo": anchor.rating})
    elif STRENGTH_OPTION_NAMES & opponent_actual.keys():
        raise EloEstimateError("Opponent strength settings are only valid for a Stockfish UCI_Elo anchor")
    _require_option_values(opponent_actual, opponent_expected, "Opponent")
    _require_configuration_options(configuration, {
        "UCI_LimitStrength": anchor.stockfish_elo is not None,
        "UCI_Elo": anchor.rating if anchor.stockfish_elo is not None else None,
    }, "Opponent")


def _validate_match_games(
    games: Any,
    expected_sequences: Mapping[str, tuple[str, ...]],
    koi_color: str,
) -> tuple[MatchGame, ...]:
    expected = set(expected_sequences)
    if not isinstance(games, list) or len(games) != OPENING_COUNT:
        raise EloEstimateError("paired color report must contain exactly 32 games")
    normalized: list[MatchGame] = []
    seen: set[str] = set()
    for index, game in enumerate(games, start=1):
        if not isinstance(game, Mapping) or game.get("position") not in expected or game.get("position") in seen or game.get("koi_color") != koi_color:
            raise EloEstimateError(f"malformed game {index}")
        opening_name = str(game["position"])
        seen.add(opening_name)
        process_status = game.get("process_status")
        if not isinstance(process_status, Mapping) or any(process_status.get(side) != "clean shutdown" for side in ("koi", "opponent")):
            raise EloEstimateError(f"process failure in game {index}")
        moves = game.get("moves")
        if not isinstance(moves, list) or not moves:
            raise EloEstimateError(f"malformed game {index}")
        if any(not isinstance(move, Mapping) or move.get("replay_legal") is not True for move in moves):
            raise EloEstimateError(f"illegal game {index}: legal replay evidence is required")
        opening_moves = expected_sequences[opening_name]
        if game.get("initial_fen") != "startpos" or len(moves) < len(opening_moves):
            raise EloEstimateError(f"opening prefix evidence does not match {opening_name}")
        for expected_move, move in zip(opening_moves, moves):
            if move.get("engine_label") != "opening" or move.get("move") != expected_move:
                raise EloEstimateError(f"opening prefix evidence does not match {opening_name}")
        result, termination = game.get("result"), game.get("termination")
        if not isinstance(result, str) or not isinstance(termination, str):
            raise EloEstimateError(f"malformed game {index}")
        if termination in {"illegal move", "timeout", "process exit", "max plies"}:
            raise EloEstimateError(f"incomplete game {index}: {termination}")
        if result == "*":
            if termination != "adjudicated draw":
                raise EloEstimateError(f"incomplete game {index}")
            result = "1/2-1/2"
        elif termination not in TERMINAL_TERMINATIONS:
            raise EloEstimateError(f"unrecognized termination in game {index}: {termination}")
        normalized.append(MatchGame(str(game["position"]), koi_color, normalize_result(result, koi_color), result))
    if seen != expected:
        raise EloEstimateError("paired color report is missing an expected opening")
    return tuple(normalized)


def validate_match_manifest(report: Mapping[str, Any], expected_openings: Mapping[str, Sequence[str]], koi_color: str, anchor: Anchor, koi_options: Mapping[str, Any], time_control: str | None, movetime_ms: int | None, koi_path: Path, evaluator: KoiEvaluator | None = None) -> tuple[MatchGame, ...]:
    """Validate a real v2 report before its games affect an Elo estimate."""

    if not isinstance(report, Mapping) or report.get("schema") != MATCH_SCHEMA:
        raise EloEstimateError("malformed match report schema")
    expected_sequences = _opening_sequences(expected_openings)
    configuration = _validate_match_configuration(
        report.get("configuration"), koi_color, time_control, movetime_ms
    )
    _validate_match_positions(report.get("positions"), expected_sequences)
    _validate_match_engine_provenance(
        report, configuration, anchor, koi_options, koi_path, evaluator
    )
    return _validate_match_games(report.get("games"), expected_sequences, koi_color)


def _powershell_executable() -> str:
    for candidate in ("pwsh", "powershell", "powershell.exe"):
        if shutil.which(candidate):
            return candidate
    raise EloEstimateError("PowerShell is required to launch tools/stability/uci_match.ps1")


def _parse_harness_paths(stdout: str) -> tuple[Path, Path]:
    json_paths, pgn_paths = [], []
    for line in stdout.splitlines():
        if line.startswith("json "):
            json_paths.append(Path(line[5:].strip()))
        elif line.startswith("pgn "):
            pgn_paths.append(Path(line[4:].strip()))
    if len(json_paths) != 1 or len(pgn_paths) != 1:
        raise EloEstimateError("match harness did not announce exactly one JSON and PGN artifact")
    return _require_file(json_paths[0], "match JSON artifact"), _require_file(pgn_paths[0], "match PGN artifact")


def _harness_command(
    powershell: str,
    koi: Path,
    replay: Path,
    anchor: Anchor,
    openings: Path,
    output_directory: Path,
    color: str,
    time_control: str | None,
    movetime_ms: int | None,
    koi_options: Mapping[str, Any],
    batch: BatchPlan | None = None,
    run_label: str = "measurement",
    evaluator: KoiEvaluator | None = None,
    options_json: KoiOptionsJson | None = None,
) -> list[str]:
    script = Path(__file__).resolve().parents[1] / "stability" / "uci_match.ps1"
    if not script.is_file():
        raise EloEstimateError(f"match harness is missing: {script}")
    batch_id = batch.pair_id if batch is not None else "batch-00"
    command = [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-KoiPath", str(koi), "-OpponentPath", str(anchor.path), "-ReplayPath", str(replay), "-OpeningFile", str(openings), "-OutputDirectory", str(output_directory), "-Games", "1", "-KoiColor", color, "-KoiRandomSeed", "1", "-Hash", "512", "-Threads", "4", "-KoiOwnBook", str(koi_options["OwnBook"]).lower(), "-KoiBookRandom", "false", "-BatchId", batch_id, "-RunLabel", run_label]
    # Stockfish at 4 threads can exceed the harness's default 5 s per-move
    # timeout under a real clock (1+0), which then aborts the ladder with an
    # opponent-provenance failure.  Give every move a generous wall-clock
    # budget: fixed-movetime ladders finish far below it, and clock ladders stop
    # relying on the harness default.
    command.extend(["-TimeoutMilliseconds", "30000"])
    if time_control is not None:
        command.extend(["-TimeControl", time_control])
    else:
        command.extend(["-MovetimeMs", str(movetime_ms)])
    if koi_options["OwnBook"]:
        command.extend(["-KoiBookFile", str(koi_options["BookFile"]), "-KoiBookDepth", str(koi_options["BookDepth"])])
    if evaluator is not None:
        command.extend(["-KoiEvalFile", str(evaluator.path), "-KoiEvaluatorMode", evaluator.mode])
    if options_json is not None:
        command.extend(["-KoiOptionsJsonPath", str(options_json.path)])
    if anchor.stockfish_elo is not None:
        command.extend(["-OpponentElo", str(anchor.rating)])
    return command


def _run_color_batch(
    powershell: str,
    koi: Path,
    replay: Path,
    anchor: Anchor,
    openings_path: Path,
    expected_openings: Mapping[str, Sequence[str]],
    output_directory: Path,
    color: str,
    time_control: str | None,
    movetime_ms: int | None,
    koi_options: Mapping[str, Any],
    batch: BatchPlan | None = None,
    run_label: str = "measurement",
    evaluator: KoiEvaluator | None = None,
    options_json: KoiOptionsJson | None = None,
) -> tuple[tuple[MatchGame, ...], list[dict[str, str]], Mapping[str, Any]]:
    command = _harness_command(
        powershell,
        koi,
        replay,
        anchor,
        openings_path,
        output_directory,
        color,
        time_control,
        movetime_ms,
        koi_options,
        batch,
        run_label,
        evaluator,
        options_json,
    )
    run_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            run_kwargs["creationflags"] = create_no_window
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            **run_kwargs,
        )
    except OSError as error:
        raise EloEstimateError(f"unable to launch match harness: {error}") from error
    if completed.returncode != 0:
        raise EloEstimateError(f"match harness failed for {anchor.id} Koi {color}: {completed.stderr.strip()}")
    json_path, pgn_path = _parse_harness_paths(completed.stdout)
    try:
        report = json.loads(json_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EloEstimateError(f"invalid match JSON artifact: {json_path}") from error
    games = validate_match_manifest(report, expected_openings, color, anchor, koi_options, time_control, movetime_ms, koi, evaluator)
    artifacts = [{"kind": "json", "path": str(json_path), "sha256": sha256_file(json_path, "match JSON artifact")}, {"kind": "pgn", "path": str(pgn_path), "sha256": sha256_file(pgn_path, "match PGN artifact")}]
    return games, artifacts, report


def _pairs_for_batch(white_games: Sequence[MatchGame], black_games: Sequence[MatchGame], openings: Sequence[str]) -> list[tuple[float, float]]:
    by_opening = {game.opening: game for game in white_games}
    black_by_opening = {game.opening: game for game in black_games}
    if len(by_opening) != OPENING_COUNT or len(black_by_opening) != OPENING_COUNT or set(by_opening) != set(openings) or set(black_by_opening) != set(openings):
        raise EloEstimateError("batch is not a complete 64-game paired opening measurement")
    return [(by_opening[name].score, black_by_opening[name].score) for name in openings]


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _output_is_external(path: Path) -> Path:
    resolved = _canonical(path)
    root = Path(__file__).resolve().parents[2]
    artifacts = root / "artifacts"
    try:
        resolved.relative_to(root)
    except ValueError:
        return resolved
    try:
        resolved.relative_to(artifacts)
    except ValueError as error:
        raise EloEstimateError("repository outputs must be under artifacts") from error
    return resolved


def _hashes(manifest: AnchorManifest, koi: Path, replay: Path, stockfish: Path, openings: Path, book: Path | None) -> dict[str, Any]:
    executable_hashes = {"koi": sha256_file(koi, "Koi executable"), "replay": sha256_file(replay, "replay executable"), "stockfish": sha256_file(stockfish, "Stockfish executable")}
    for anchor in manifest.anchors:
        if anchor.stockfish_elo is None:
            executable_hashes[f"lower:{anchor.id}"] = sha256_file(anchor.path, "lower anchor executable")
    return {"manifest": manifest.sha256, "executables": executable_hashes, "openings": sha256_file(openings, "opening corpus"), "book": sha256_file(book, "book file") if book is not None else None}


def _estimate_summary(games: Sequence[MatchGame], pairs: Mapping[int, Sequence[tuple[float, float]]], lower: int, upper: int) -> dict[str, Any]:
    wins = sum(game.score == 1.0 for game in games)
    draws = sum(game.score == 0.5 for game in games)
    losses = sum(game.score == 0.0 for game in games)
    results = {"games": len(games), "wins": wins, "draws": draws, "losses": losses, "score": sum(game.score for game in games) / len(games) if games else 0.0}
    if not games:
        return {"results": results, "estimate": {"elo": None, "ci95_low": None, "ci95_high": None, "half_width": None, "reliability": "not-run", "low_confidence": True, "lower_bound": lower, "upper_bound": upper}}
    by_anchor: dict[int, list[float]] = {}
    for rating, paired in pairs.items():
        by_anchor[rating] = [score for pair in paired for score in pair]
    fit = fit_rating(by_anchor)
    samples = paired_bootstrap(pairs)
    ci_low, ci_high = bootstrap_ci(samples)
    half_width = (ci_high - ci_low) / 2.0
    low_confidence = fit.elo is None or half_width > 100.0
    return {"results": results, "estimate": {"elo": fit.elo, "ci95_low": ci_low, "ci95_high": ci_high, "half_width": half_width, "reliability": "low" if low_confidence else "moderate", "low_confidence": low_confidence, "lower_bound": fit.lower_bound, "upper_bound": fit.upper_bound, "raw_logistic_elo": round(fit.raw_elo, 3), "jeffreys_smoothed_scores": {str(key): value for key, value in fit.smoothed_scores.items()}}}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--koi", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--stockfish", required=True, type=Path)
    parser.add_argument("--anchors", "--anchor-manifest", required=True, type=Path)
    parser.add_argument("--openings", required=True, type=Path)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--time-control")
    limit.add_argument("--movetime-ms", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--hash", dest="hash_mb", type=int, default=512)
    parser.add_argument("--speed", type=int, default=100)
    parser.add_argument("--min-games", type=int, default=128)
    parser.add_argument("--max-games", type=int, default=320)
    parser.add_argument("--prior-elo", required=True, type=int)
    parser.add_argument("--mode", choices=("no-book", "book"), default="no-book")
    parser.add_argument("--book", type=Path)
    parser.add_argument(
        "--koi-eval-file",
        type=Path,
        help="Koi NNUE network for the Koi side; the match harness attests it and its SHA-256 is recorded",
    )
    parser.add_argument(
        "--koi-options-json",
        type=Path,
        help="extra Koi options JSON forwarded to the match harness; EvalFile is not allowed here",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--schedule-export", type=Path, help="write the paired schedule artifact")
    parser.add_argument("--schedule-import", type=Path, help="reuse a previously exported paired schedule")
    parser.add_argument(
        "--all-anchors",
        action="store_true",
        help="calibration sweep: run one initial paired batch for every anchor",
    )
    parser.add_argument("--run-label", choices=("measurement", "before", "after"), default="measurement")
    parser.add_argument("--dry-run", action="store_true")
    return parser


@dataclass(frozen=True)
class ValidatedRunConfig:
    koi: Path
    replay: Path
    stockfish: Path
    openings_path: Path
    openings: tuple[Opening, ...]
    manifest: AnchorManifest
    time_control: str | None
    movetime_ms: int | None
    options: dict[str, Any]
    output: Path
    hashes: dict[str, Any]
    evaluator: KoiEvaluator | None
    options_json: KoiOptionsJson | None


@dataclass(frozen=True)
class ResolvedSchedule:
    planned: tuple[BatchPlan, ...]
    manifest: dict[str, Any]
    imported: bool
    all_anchors: bool
    exported_path: Path | None


@dataclass(frozen=True)
class ExecutionOutcome:
    games: list[MatchGame]
    pairs: dict[int, list[tuple[float, float]]]
    artifacts: list[dict[str, str]]
    reports: list[dict[str, Any]]
    executed: list[BatchPlan]
    evaluator_attestation: Mapping[str, Any] | None


def _validate_arguments(args: argparse.Namespace) -> ValidatedRunConfig:
    if args.threads != 4 or args.hash_mb != 512 or args.speed != 100:
        raise EloEstimateError("this estimator requires --threads 4 --hash 512 --speed 100")
    if args.min_games not in {128, 192, 256, 320} or args.max_games not in {128, 192, 256, 320} or args.min_games > args.max_games:
        raise EloEstimateError("--min-games and --max-games must be 128/192/256/320 with min <= max")
    if args.movetime_ms is not None and args.movetime_ms <= 0:
        raise EloEstimateError("--movetime-ms must be positive")
    time_control = args.time_control or (None if args.movetime_ms is not None else "1+0")
    if time_control is not None and re.fullmatch(r"[1-9][0-9]*\+[0-9]+", time_control) is None:
        raise EloEstimateError("--time-control must use minutes+increment, for example 1+0")
    koi, replay, stockfish = _require_file(args.koi, "Koi executable"), _require_file(args.replay, "replay executable"), _require_file(args.stockfish, "Stockfish executable")
    openings_path, openings = _require_file(args.openings, "opening corpus"), load_openings(args.openings)
    manifest = load_anchor_manifest(args.anchors, stockfish, args.prior_elo)
    book = _require_file(args.book, "book file") if args.book is not None else None
    evaluator = load_koi_evaluator(args.koi_eval_file) if args.koi_eval_file is not None else None
    options_json = load_koi_options_json(args.koi_options_json) if args.koi_options_json is not None else None
    options = koi_option_set(args.mode, book)
    if evaluator is not None:
        options["EvalFile"] = str(evaluator.path)
    output = _output_is_external(args.output)
    if output.exists() and output.is_dir():
        raise EloEstimateError(f"output path is a directory: {output}")
    protected_inputs = (
        ("Koi executable", koi),
        ("replay executable", replay),
        ("Stockfish executable", stockfish),
        ("opening corpus", openings_path),
        ("anchor manifest", manifest.path),
        ("book file", book),
        ("Koi EvalFile", evaluator.path if evaluator is not None else None),
        ("Koi options JSON", options_json.path if options_json is not None else None),
        ("schedule import", args.schedule_import),
    )
    for label, input_path in protected_inputs:
        if input_path is not None and _same_path(output, input_path):
            raise EloEstimateError(f"output path must not overwrite {label}: {output}")
    return ValidatedRunConfig(
        koi=koi,
        replay=replay,
        stockfish=stockfish,
        openings_path=openings_path,
        openings=openings,
        manifest=manifest,
        time_control=time_control,
        movetime_ms=args.movetime_ms,
        options=options,
        output=output,
        hashes=_hashes(manifest, koi, replay, stockfish, openings_path, book),
        evaluator=evaluator,
        options_json=options_json,
    )


def _resolve_schedule(args: argparse.Namespace, config: ValidatedRunConfig) -> ResolvedSchedule:
    opening_names = tuple(opening.name for opening in config.openings)
    all_anchor_schedule = args.all_anchors
    if args.schedule_import is not None:
        _output_is_external(args.schedule_import)
        planned_schedule = tuple(import_schedule(
            args.schedule_import,
            config.manifest.anchors,
            expected_openings=opening_names,
            prior_elo=args.prior_elo,
            require_all_anchors=args.all_anchors,
        ))
        imported_schedule = True
        all_anchor_schedule = all_anchor_schedule or sum(
            batch.phase == "initial" for batch in planned_schedule
        ) > 2
        if sum(batch.games for batch in planned_schedule) > args.max_games:
            raise EloEstimateError("imported schedule exceeds --max-games")
        if sum(batch.games for batch in planned_schedule) < args.min_games:
            raise EloEstimateError("imported schedule does not reach --min-games")
    else:
        planned_schedule = tuple(plan_schedule(
            config.manifest.anchors,
            args.prior_elo,
            args.max_games,
            opening_names=opening_names,
            include_all_anchors=args.all_anchors,
        ))
        imported_schedule = False

    schedule_manifest = build_schedule_manifest(
        planned_schedule,
        prior_elo=args.prior_elo,
        opening_names=opening_names,
        include_all_anchors=all_anchor_schedule,
    )
    exported_schedule_path: Path | None = None
    if args.schedule_export is not None:
        exported_schedule_path = _output_is_external(args.schedule_export)
        export_schedule(
            exported_schedule_path,
            planned_schedule,
            prior_elo=args.prior_elo,
            opening_names=opening_names,
            include_all_anchors=all_anchor_schedule,
        )
    return ResolvedSchedule(
        planned=planned_schedule,
        manifest=schedule_manifest,
        imported=imported_schedule,
        all_anchors=all_anchor_schedule,
        exported_path=exported_schedule_path,
    )


def _execute_schedule(
    args: argparse.Namespace,
    config: ValidatedRunConfig,
    resolved: ResolvedSchedule,
) -> ExecutionOutcome:
    artifacts: list[dict[str, str]] = []
    all_games: list[MatchGame] = []
    pairs: dict[int, list[tuple[float, float]]] = {}
    reports: list[dict[str, Any]] = []
    executed: list[BatchPlan] = []
    evaluator_attestation: Mapping[str, Any] | None = None
    if args.dry_run:
        return ExecutionOutcome(all_games, pairs, artifacts, reports, executed, evaluator_attestation)

    opening_names = [opening.name for opening in config.openings]
    opening_sequences = {opening.name: opening.moves for opening in config.openings}
    powershell = _powershell_executable()
    artifact_root = config.output.parent / f"{config.output.stem}-artifacts"
    schedule = list(resolved.planned)
    while schedule:
        batch = schedule.pop(0)
        batch_directory = artifact_root / f"batch-{batch.ordinal:02d}-{batch.anchor.id}"
        white, white_artifacts, white_report = _run_color_batch(
            powershell, config.koi, config.replay, batch.anchor, config.openings_path,
            opening_sequences, batch_directory / "white", "white", config.time_control,
            config.movetime_ms, config.options, batch, args.run_label,
            config.evaluator, config.options_json,
        )
        black, black_artifacts, black_report = _run_color_batch(
            powershell, config.koi, config.replay, batch.anchor, config.openings_path,
            opening_sequences, batch_directory / "black", "black", config.time_control,
            config.movetime_ms, config.options, batch, args.run_label,
            config.evaluator, config.options_json,
        )
        if config.evaluator is not None and evaluator_attestation is None:
            evaluator_attestation = white_report["configuration"]["koi_evaluator_attestation"]
        pairs.setdefault(batch.anchor.rating, []).extend(_pairs_for_batch(white, black, opening_names))
        all_games.extend(white)
        all_games.extend(black)
        artifacts.extend(white_artifacts + black_artifacts)
        reports.extend([
            {"anchor_id": batch.anchor.id, "color": "white", "engine_ids": white_report["engines"]},
            {"anchor_id": batch.anchor.id, "color": "black", "engine_ids": black_report["engines"]},
        ])
        executed.append(batch)
        if len(all_games) < args.min_games or len(all_games) >= args.max_games or resolved.imported:
            continue
        interim = _estimate_summary(
            all_games, pairs, config.manifest.anchors[0].rating, config.manifest.anchors[-1].rating
        )
        stockfish_floor = min(
            anchor.rating for anchor in config.manifest.anchors if anchor.stockfish_elo is not None
        )
        if (
            interim["estimate"]["raw_logistic_elo"] < stockfish_floor
            and not any(anchor.stockfish_elo is None for anchor in config.manifest.anchors)
        ):
            raise EloEstimateError(
                "an external lower anchor is required because the fitted estimate is below the Stockfish floor"
            )
        if not interim["estimate"]["low_confidence"]:
            schedule.clear()
    if resolved.exported_path is not None:
        artifacts.append({
            "kind": "schedule",
            "path": str(resolved.exported_path),
            "sha256": sha256_file(resolved.exported_path, "schedule artifact"),
        })
    return ExecutionOutcome(all_games, pairs, artifacts, reports, executed, evaluator_attestation)


def _build_report_payload(
    args: argparse.Namespace,
    config: ValidatedRunConfig,
    resolved: ResolvedSchedule,
    outcome: ExecutionOutcome,
) -> dict[str, Any]:
    summary = _estimate_summary(
        outcome.games, outcome.pairs,
        config.manifest.anchors[0].rating, config.manifest.anchors[-1].rating,
    )
    configuration: dict[str, Any] = {
        "measurement": {
            "label": LOCAL_ELO_MEASUREMENT_LABEL,
            "perspective": "Koi",
            "prior_elo": args.prior_elo,
            "min_games": args.min_games,
            "max_games": args.max_games,
            "all_anchors": resolved.all_anchors,
        },
        "mode": args.mode,
        "time_control": config.time_control,
        "movetime_ms": config.movetime_ms,
        "no_book_options": koi_option_set("no-book", None),
        "book_options": koi_option_set("book", args.book) if args.book is not None else None,
        "active_koi_options": config.options,
        "engine_requirements": {
            "koi": {"path": str(config.koi), "options": config.options},
            "stockfish": {"path": str(config.stockfish), "options": {"UCI_LimitStrength": True}},
        },
        "hashes": config.hashes,
        "bootstrap": {
            "samples": BOOTSTRAP_SAMPLES,
            "seed": BOOTSTRAP_SEED,
            "unit": "paired opening (Koi White plus Koi Black)",
        },
        "run_label": args.run_label,
    }
    if config.evaluator is not None:
        configuration["koi_evaluator"] = {
            "eval_file": {
                "path": str(config.evaluator.path),
                "sha256": config.evaluator.sha256,
                "size_bytes": config.evaluator.size_bytes,
                "container_version": config.evaluator.container_version,
                "evaluator_mode": config.evaluator.mode,
            },
            "attestation": (
                dict(outcome.evaluator_attestation)
                if outcome.evaluator_attestation is not None else None
            ),
        }
    if config.options_json is not None:
        configuration["koi_options_json"] = {
            "path": str(config.options_json.path),
            "sha256": config.options_json.sha256,
        }
    reported_batches = resolved.planned if args.dry_run else outcome.executed
    schedule_path = (
        str(args.schedule_import) if args.schedule_import is not None
        else (str(resolved.exported_path) if resolved.exported_path is not None else None)
    )
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": 1,
        "timestamp": _utc_timestamp(),
        "estimate": summary["estimate"],
        "results": summary["results"],
        "anchors": [
            {
                "id": anchor.id,
                "path": str(anchor.path),
                "rating": anchor.rating,
                "rating_source": anchor.rating_source,
                "stockfish_uci_elo": anchor.stockfish_elo,
            }
            for anchor in config.manifest.anchors
        ],
        "batches": [
            {
                "ordinal": batch.ordinal,
                "pair_id": batch.pair_id,
                "phase": batch.phase,
                "anchor_id": batch.anchor.id,
                "anchor_rating": batch.anchor.rating,
                "games": batch.games,
                "opening_names": list(batch.opening_names),
            }
            for batch in reported_batches
        ],
        "schedule": {
            "schema": resolved.manifest["schema"],
            "schedule_sha256": resolved.manifest["schedule_sha256"],
            "source": "imported" if resolved.imported else "planned",
            "path": schedule_path,
        },
        "configuration": configuration,
        "artifacts": outcome.artifacts,
        "engine_provenance": outcome.reports,
    }
    report["reproducibility_hash"] = reproducibility_hash(report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        config = _validate_arguments(args)
        resolved = _resolve_schedule(args, config)
        outcome = _execute_schedule(args, config, resolved)
        report = _build_report_payload(args, config, resolved, outcome)
        _write_text_atomic(config.output, json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"report {config.output}")
        return 0
    except (EloEstimateError, OSError, json.JSONDecodeError) as error:
        print(f"elo_estimate: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
