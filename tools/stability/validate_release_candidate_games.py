"""Validate Cute Chess PGN and stability-report artifacts for release gates.

This script intentionally uses only the Python standard library and the
repository's koi_chess compatibility library, so both Windows and Linux CI can
run the same artifact checks.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter


REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "tools" / "measurement"))
import koi_chess as chess  # noqa: E402


OPENING_LINE = re.compile(
    r"^(?P<name>[^|#\s]+)\s*\|\s*(?P<moves>[a-h][1-8][a-h][1-8][nbrq]?(?:\s+[a-h][1-8][a-h][1-8][nbrq]?)*)\s*$"
)
RESULTS = {"1-0", "0-1", "1/2-1/2"}
UCI_MOVE = re.compile(r"^[a-h][1-8][a-h][1-8][nbrq]?$")
NNUE_EVALUATOR_MODES = frozenset({"nnue-v4", "nnue-v5", "nnue-v6", "nnue-v8", "nnue-v9", "nnue-v10", "nnue-v11", "nnue-v12", "nnue-v13", "nnue-v14"})
EVALUATOR_MODES = frozenset({"classical"}) | NNUE_EVALUATOR_MODES
SHA256_HEX = re.compile(r"^[0-9a-fA-F]{64}$")
GIT_SHA_HEX = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
PGN_EVENT_SPLIT_RE = re.compile(r"(?m)(?=^\[Event )")
PGN_RESULT_HEADER_RE = re.compile(r'(?m)^\[Result\s+"([^"]+)"\]\s*$')
PGN_COMMENT_RE = re.compile(r"\{[^}]*\}|;[^\n]*")
PGN_UCI_MOVE_RE = re.compile(r"(?<![A-Za-z0-9])[a-h][1-8][a-h][1-8][nbrq]?(?![A-Za-z0-9])")
BESTMOVE_LINE_RE = re.compile(
    r"bestmove\s+([a-h][1-8][a-h][1-8][nbrq]?)(?:\s+ponder\s+[a-h][1-8][a-h][1-8][nbrq]?)?"
)


def _opening_fens(openings: dict[str, tuple[str, ...]]) -> dict[str, str]:
    fens: dict[str, str] = {}
    for name, uci_moves in openings.items():
        board = chess.Board()
        for move_text in uci_moves:
            board.push(chess.Move.from_uci(move_text))
        fens[name] = board.fen()
    return fens


def _read_openings(path: pathlib.Path, errors: list[str]) -> dict[str, tuple[str, ...]]:
    openings: dict[str, tuple[str, ...]] = {}
    if path.is_dir():
        errors.append(f"opening file must be a regular file, not a directory: {path}")
        return openings
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as error:
        errors.append(f"opening file could not be read: {error}")
        return openings

    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = OPENING_LINE.fullmatch(line)
        if not match:
            errors.append(f"opening file line {number} is malformed")
            continue
        name = match.group("name")
        if name in openings:
            errors.append(f"opening file repeats entry '{name}'")
            continue
        moves = tuple(match.group("moves").split())
        board = chess.Board()
        legal = True
        for move_text in moves:
            try:
                move = chess.Move.from_uci(move_text)
                if not board.is_legal(move):
                    legal = False
                    break
                board.push(move)
            except (ValueError, IndexError):
                legal = False
                break
        if not legal:
            errors.append(f"opening '{name}' contains an illegal UCI move")
            continue
        openings[name] = moves
    if not openings:
        errors.append("opening file contains no valid entries")
    return openings


def _load_json(path: pathlib.Path, description: str, errors: list[str]):
    if path.is_dir():
        errors.append(f"{description} must be a regular file, not a directory: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"{description} could not be read as JSON: {error}")
        return None


def _pgn_games(path: pathlib.Path, errors: list[str]):
    games = []
    if path.is_dir():
        errors.append(f"PGN must be a regular file, not a directory: {path}")
        return games
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            while game := chess.pgn.read_game(stream):
                games.append(game)
    except (OSError, UnicodeError) as error:
        errors.append(f"PGN could not be read: {error}")
    return games


def _uci_pgn_games(path: pathlib.Path, errors: list[str]):
    if path.is_dir():
        errors.append(f"PGN must be a regular file, not a directory: {path}")
        return []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        errors.append(f"PGN could not be read: {error}")
        return []
    blocks = [block for block in PGN_EVENT_SPLIT_RE.split(text.strip()) if block.strip()]
    parsed = []
    for index, block in enumerate(blocks, 1):
        if '[MoveFormat "UCI coordinate notation"]' not in block:
            errors.append(f"PGN game {index} is missing its UCI coordinate move format")
        result_match = PGN_RESULT_HEADER_RE.search(block)
        result = result_match.group(1) if result_match else None
        if "\n\n" not in block:
            errors.append(f"PGN game {index} has no movetext")
            movetext = ""
        else:
            movetext = block.split("\n\n", 1)[1]
        movetext = PGN_COMMENT_RE.sub(" ", movetext)
        tokens = PGN_UCI_MOVE_RE.findall(movetext)
        parsed.append({"moves": tokens, "result": result})
    return parsed


def _validate_package_binding(
    report: dict,
    errors: list[str],
    *,
    expected_candidate_executable_sha256: str | None,
    expected_package_archive_sha256: str | None,
    expected_source_commit: str | None,
) -> None:
    has_expectations = any(value is not None for value in (
        expected_candidate_executable_sha256,
        expected_package_archive_sha256,
        expected_source_commit,
    ))

    binding = report.get("package_binding")
    if binding is None and not has_expectations:
        return
    if not isinstance(binding, dict):
        errors.append("report has no package binding for the expected executable/package/source")
        return
    if binding.get("schema") != "koi-package-binding-v1":
        errors.append("package binding has an unsupported schema")

    manifest_sha256 = binding.get("package_manifest_sha256")
    if not isinstance(manifest_sha256, str) or not SHA256_HEX.fullmatch(manifest_sha256):
        errors.append("package binding has no valid package manifest SHA-256")
    archive_sha256 = binding.get("package_archive_sha256")
    if not isinstance(archive_sha256, str) or not SHA256_HEX.fullmatch(archive_sha256):
        errors.append("package binding has no valid package archive SHA-256")
    elif (expected_package_archive_sha256 is not None and
          archive_sha256.casefold() != expected_package_archive_sha256.casefold()):
        errors.append("package archive SHA-256 does not match the expected archive")

    source_commit = binding.get("source_commit")
    if not isinstance(source_commit, str) or GIT_SHA_HEX.fullmatch(source_commit) is None:
        errors.append("package binding has no valid source commit")
    elif (expected_source_commit is not None and
          source_commit.casefold() != expected_source_commit.casefold()):
        errors.append("package source commit does not match the expected source commit")
    if binding.get("source_dirty") is not False:
        errors.append("package source provenance is dirty or unverified")

    identity = binding.get("executable_identity")
    if not isinstance(identity, dict):
        errors.append("package binding has no executable identity")
        return
    executable_sha256 = identity.get("sha256")
    if not isinstance(executable_sha256, str) or not SHA256_HEX.fullmatch(executable_sha256):
        errors.append("package binding has no valid executable SHA-256")
    elif (expected_candidate_executable_sha256 is not None and
          executable_sha256.casefold() != expected_candidate_executable_sha256.casefold()):
        errors.append("candidate executable SHA-256 does not match the expected executable")

    relative_path = identity.get("package_relative_path")
    normalized_relative_path = relative_path.replace("\\", "/") if isinstance(relative_path, str) else ""
    if (not normalized_relative_path or normalized_relative_path.startswith("/") or
            ".." in normalized_relative_path.split("/")):
        errors.append("package binding has an invalid executable package-relative path")

    engines = report.get("engines")
    koi_engines = [engine for engine in engines if isinstance(engine, dict) and engine.get("label") == "Koi"] if isinstance(engines, list) else []
    if len(koi_engines) != 1:
        errors.append("package binding requires exactly one Koi engine identity")
        return
    koi = koi_engines[0]
    hashes = koi.get("hashes")
    reported_sha256 = hashes.get("executable_sha256") if isinstance(hashes, dict) else None
    for field in ("path", "name", "version"):
        if not isinstance(identity.get(field), str) or not identity.get(field):
            errors.append(f"package binding has no executable {field}")
        elif identity.get(field) != koi.get(field):
            errors.append(f"package binding executable {field} does not match the Koi engine report")
    if (not isinstance(reported_sha256, str) or not SHA256_HEX.fullmatch(reported_sha256) or
            not isinstance(executable_sha256, str) or
            reported_sha256.casefold() != executable_sha256.casefold()):
        errors.append("package binding executable hash does not match the Koi engine report")
    if (expected_candidate_executable_sha256 is not None and
            (not isinstance(reported_sha256, str) or
             reported_sha256.casefold() != expected_candidate_executable_sha256.casefold())):
        errors.append("Koi engine executable SHA-256 does not match the expected executable")


def _validate_uci_configuration(
    report: dict,
    errors: list[str],
    *,
    expected_color: str,
    expected_time_control: str,
    expected_threads: int,
    expected_max_moves: int,
    expected_evaluator_mode: str | None,
    expected_evalfile_sha256: str | None,
) -> dict:
    configuration = report.get("configuration")
    if not isinstance(configuration, dict):
        errors.append("UCI match report has no configuration object")
        configuration = {}
    expected_configuration = {
        "max_plies": expected_max_moves,
        "koi_color": expected_color,
        "time_control": expected_time_control,
        "threads": expected_threads,
        "koi_own_book": False,
    }
    for key, value in expected_configuration.items():
        if configuration.get(key) != value:
            errors.append(f"configuration {key} is {configuration.get(key)!r}; expected {value!r}")

    if expected_evalfile_sha256 is not None and expected_evaluator_mode is None:
        errors.append("expected evaluator mode is required with an expected EvalFile SHA-256")
    if expected_evaluator_mode is None:
        return configuration

    if expected_evaluator_mode not in EVALUATOR_MODES:
        errors.append(f"unsupported expected evaluator mode {expected_evaluator_mode!r}")
    elif configuration.get("koi_evaluator_mode") != expected_evaluator_mode:
        errors.append(
            "configuration koi_evaluator_mode is "
            f"{configuration.get('koi_evaluator_mode')!r}; expected {expected_evaluator_mode!r}"
        )

    if expected_evaluator_mode == "classical":
        if expected_evalfile_sha256 is not None:
            errors.append("classical evaluator mode must not specify an expected EvalFile SHA-256")
        if configuration.get("koi_evalfile_sha256") not in (None, ""):
            errors.append("classical evaluator report must not claim an EvalFile SHA-256")
        return configuration

    if expected_evaluator_mode in EVALUATOR_MODES:
        if expected_evalfile_sha256 is None:
            errors.append("expected EvalFile SHA-256 is required for a nonclassical evaluator mode")
        elif not SHA256_HEX.fullmatch(expected_evalfile_sha256):
            errors.append("expected EvalFile SHA-256 must contain 64 hexadecimal characters")

        actual_hash = configuration.get("koi_evalfile_sha256")
        if not isinstance(actual_hash, str) or not SHA256_HEX.fullmatch(actual_hash):
            errors.append("configuration has no valid koi_evalfile_sha256")
        elif expected_evalfile_sha256 is not None and actual_hash.casefold() != expected_evalfile_sha256.casefold():
            errors.append("configuration koi_evalfile_sha256 does not match the expected EvalFile hash")

        evalfile_path = configuration.get("koi_evalfile_path")
        if not isinstance(evalfile_path, str) or not evalfile_path.strip():
            errors.append("configuration has no koi_evalfile_path")

        attestation = configuration.get("koi_evaluator_attestation")
        if not isinstance(attestation, dict):
            errors.append("configuration has no koi_evaluator_attestation object")
            attestation = {}
        confirmation = attestation.get("nnue_enabled_confirmation")
        expected_confirmation = f"info string NNUE enabled from {evalfile_path}"
        if not isinstance(confirmation, str) or confirmation.casefold() != expected_confirmation.casefold():
            errors.append("Koi did not confirm NNUE enabled from the reported EvalFile path")
        rejections = attestation.get("evalfile_rejections")
        if not isinstance(rejections, list):
            errors.append("Koi evaluator attestation has no EvalFile rejection list")
        elif rejections:
            errors.append("Koi evaluator attestation records an EvalFile rejection")
    return configuration


def _validate_uci_game_moves(
    index: int,
    board,
    game_moves: list,
    opening_plies: int,
    has_opening: bool,
    errors: list[str],
) -> None:
    for ply, move_record in enumerate(game_moves, 1):
        if not isinstance(move_record, dict):
            errors.append(f"game {index} ply {ply} is not a move record")
            continue
        move_text = move_record.get("move")
        if not isinstance(move_text, str) or not UCI_MOVE.fullmatch(move_text):
            errors.append(f"game {index} ply {ply} has invalid UCI move {move_text!r}")
            continue
        try:
            move = chess.Move.from_uci(move_text)
            if move_record.get("replay_legal") is not True or not board.is_legal(move):
                errors.append(f"game {index} ply {ply} contains an illegal move")
                continue
            if move_record.get("side") != ("w" if board.turn else "b"):
                errors.append(f"game {index} ply {ply} has an incorrect side-to-move record")
            board.push(move)
        except (ValueError, IndexError) as error:
            errors.append(f"game {index} ply {ply} cannot be replayed: {error}")
            continue
        bestmove = move_record.get("bestmove_line")
        if has_opening and ply <= opening_plies:
            if move_record.get("engine_label") != "opening" or bestmove:
                errors.append(f"game {index} ply {ply} has an invalid curated opening record")
        else:
            match = BESTMOVE_LINE_RE.fullmatch(str(bestmove or ""))
            if match is None or match.group(1) != move_text:
                errors.append(f"game {index} ply {ply} has missing, duplicate, or mismatched bestmove")
        if move_record.get("book_used") is True:
            errors.append(f"game {index} ply {ply} used the Koi opening book")


_ALLOWED_UCI_TERMINATIONS = frozenset({
    "max plies", "checkmate", "stalemate", "threefold repetition",
    "fivefold repetition", "fifty-move rule", "75-move rule",
    "insufficient material", "resignation", "rule draw",
})

_UCI_GAME_FAILURE_KEYS = (
    "failure", "failures", "errors", "protocol_errors", "crashes",
    "illegal_moves", "missing_bestmoves", "duplicate_bestmoves",
)


def _validate_uci_game_record(
    index: int,
    game: object,
    pgn_games: list[dict],
    openings: dict[str, tuple[str, ...]],
    opening_fens: dict[str, str],
    opening_counts: Counter[str],
    *,
    expected_color: str,
    expected_max_moves: int,
    errors: list[str],
) -> None:
    if not isinstance(game, dict):
        errors.append(f"report game {index} is not an object")
        return
    game_moves = game.get("moves")
    if not isinstance(game_moves, list):
        errors.append(f"report game {index} has no move array")
        game_moves = []
    if index <= len(pgn_games):
        pgn_game = pgn_games[index - 1]
        json_moves = [record.get("move") for record in game_moves if isinstance(record, dict)]
        if pgn_game["moves"] != json_moves:
            errors.append(f"PGN game {index} moves do not match the JSON move records")
        if pgn_game["result"] != game.get("result"):
            errors.append(f"PGN game {index} result does not match the JSON move record")

    initial_fen = game.get("initial_fen", game.get("position", "startpos"))
    try:
        board = chess.Board() if initial_fen == "startpos" else chess.Board(str(initial_fen))
    except ValueError as error:
        errors.append(f"game {index} has invalid initial FEN: {error}")
        return

    move_texts = [record.get("move") for record in game_moves if isinstance(record, dict)]
    opening_name = None
    opening_plies = 0
    if openings:
        recorded_name = game.get("position")
        if recorded_name not in openings:
            errors.append(f"report game {index} names an unknown curated opening {recorded_name!r}")
        else:
            opening_moves = openings[recorded_name]
            if initial_fen != "startpos" and board.fen() == opening_fens[recorded_name]:
                opening_name = recorded_name
            elif tuple(move_texts[: len(opening_moves)]) == opening_moves:
                opening_name = recorded_name
                opening_plies = len(opening_moves)
        if opening_name is None:
            errors.append(f"report game {index} does not match a curated opening")
        else:
            opening_counts[opening_name] += 1

    plies_after_opening = len(game_moves) - opening_plies
    if plies_after_opening < 1:
        errors.append(f"game {index} has no engine moves after its opening")

    termination = game.get("termination")
    result = game.get("result")
    if game.get("koi_color") != expected_color:
        errors.append(
            f"game {index} Koi color is {game.get('koi_color')!r}; expected {expected_color!r}"
        )
    if termination not in _ALLOWED_UCI_TERMINATIONS:
        errors.append(f"game {index} has failing or unknown termination {termination!r}")
    for key in _UCI_GAME_FAILURE_KEYS:
        if game.get(key):
            errors.append(f"game {index} reports {key.replace('_', ' ')}")
    if result == "*":
        if termination != "max plies" or plies_after_opening != expected_max_moves:
            errors.append(
                f"game {index} is unfinished without reaching the configured max-plies termination"
            )
    elif result not in RESULTS:
        errors.append(f"game {index} has invalid result {result!r}")
    if termination == "max plies" and plies_after_opening != expected_max_moves:
        errors.append(
            f"game {index} ended at {plies_after_opening} plies after its opening; "
            f"expected exactly {expected_max_moves}"
        )
    if plies_after_opening > expected_max_moves:
        errors.append(f"game {index} exceeds the {expected_max_moves}-ply cap")

    process_status = game.get("process_status")
    if not isinstance(process_status, dict) or not process_status:
        errors.append(f"game {index} has no engine process status")
    elif any(label not in process_status for label in ("koi", "opponent")):
        missing = ", ".join(label for label in ("koi", "opponent") if label not in process_status)
        errors.append(f"game {index} is missing {missing} process status")
    elif any(status != "clean shutdown" for status in process_status.values()):
        errors.append(f"game {index} has an engine crash or unclean process status")

    _validate_uci_game_moves(
        index, board, game_moves, opening_plies, opening_name is not None, errors
    )


def _validate_uci_match(
    pgn_file: pathlib.Path,
    report: dict,
    openings_file: pathlib.Path,
    *,
    expected_games: int,
    expected_color: str,
    expected_time_control: str,
    expected_threads: int,
    expected_max_moves: int,
    expected_opening_count: int,
    expected_evaluator_mode: str | None,
    expected_evalfile_sha256: str | None,
    expected_candidate_executable_sha256: str | None,
    expected_package_archive_sha256: str | None,
    expected_source_commit: str | None,
) -> list[str]:
    errors: list[str] = []
    _validate_package_binding(
        report,
        errors,
        expected_candidate_executable_sha256=expected_candidate_executable_sha256,
        expected_package_archive_sha256=expected_package_archive_sha256,
        expected_source_commit=expected_source_commit,
    )
    openings = _read_openings(openings_file, errors) if expected_opening_count else {}
    if len(openings) != expected_opening_count:
        errors.append(
            f"opening file has {len(openings)} valid entries; expected {expected_opening_count}"
        )
    _validate_uci_configuration(
        report,
        errors,
        expected_color=expected_color,
        expected_time_control=expected_time_control,
        expected_threads=expected_threads,
        expected_max_moves=expected_max_moves,
        expected_evaluator_mode=expected_evaluator_mode,
        expected_evalfile_sha256=expected_evalfile_sha256,
    )
    games = report.get("games")
    if not isinstance(games, list):
        errors.append("UCI match report has no games array")
        games = []
    if len(games) != expected_games:
        errors.append(f"report contains {len(games)} games; expected {expected_games}")

    pgn_games = _uci_pgn_games(pgn_file, errors)
    if len(pgn_games) != expected_games:
        errors.append(f"PGN contains {len(pgn_games)} games; expected {expected_games}")
    if len(pgn_games) != len(games):
        errors.append(f"PGN/report game counts differ ({len(pgn_games)} versus {len(games)})")

    opening_fens = _opening_fens(openings)
    opening_counts: Counter[str] = Counter()
    for index, game in enumerate(games, 1):
        _validate_uci_game_record(
            index,
            game,
            pgn_games,
            openings,
            opening_fens,
            opening_counts,
            expected_color=expected_color,
            expected_max_moves=expected_max_moves,
            errors=errors,
        )

    missing_openings = sorted(set(openings) - set(opening_counts))
    if missing_openings:
        errors.append("report does not cover curated openings: " + ", ".join(missing_openings))
    return errors


def _opening_match(
    game,
    openings: dict[str, tuple[str, ...]],
    fen_to_opening: dict[str, str] | None = None,
) -> tuple[str, int] | None:
    if fen_to_opening is None:
        fen_to_opening = {fen: name for name, fen in _opening_fens(openings).items()}
    root_fen = game.board().fen()
    if root_fen in fen_to_opening:
        return fen_to_opening[root_fen], 0

    # Cute Chess/EPD versions differ in whether they keep the selected opening
    # in the PGN SetUp/FEN headers or replay its moves in the mainline.
    played_moves = [node.move.uci() for node in game.mainline()]
    for name, uci_moves in openings.items():
        if tuple(played_moves[: len(uci_moves)]) == uci_moves:
            return name, len(uci_moves)
    return None


def _validate_cutechess_report(
    report: dict,
    *,
    expected_games: int,
    expected_color: str,
    expected_time_control: str,
    expected_threads: int,
    expected_max_moves: int,
    errors: list[str],
) -> None:
    if report.get("schema") != "koi-cutechess-stability-v1":
        errors.append("stability report has an unexpected schema")
    configuration = report.get("configuration")
    results = report.get("results")
    if not isinstance(configuration, dict):
        errors.append("stability report has no configuration object")
        configuration = {}
    if not isinstance(results, dict):
        errors.append("stability report has no results object")
        results = {}

    expected_configuration = {
        "games": expected_games,
        "koi_color": expected_color,
        "time_control": expected_time_control,
        "threads": expected_threads,
        "max_moves": expected_max_moves,
        "own_book": False,
    }
    for key, value in expected_configuration.items():
        if configuration.get(key) != value:
            errors.append(
                f"configuration {key} is {configuration.get(key)!r}; expected {value!r}"
            )

    if results.get("exit_code") != 0:
        errors.append(f"Cute Chess process exit code is {results.get('exit_code')!r}; expected 0")
    if results.get("termination_classification") != "completed":
        errors.append(
            "Cute Chess termination is "
            f"{results.get('termination_classification')!r}; expected 'completed'"
        )
    for key in ("started_games", "finished_games"):
        if results.get(key) != expected_games:
            errors.append(f"report {key} is {results.get(key)!r}; expected {expected_games}")
    if results.get("failures") != 0:
        errors.append(f"report records {results.get('failures')!r} failures; expected 0")
    if results.get("failure_lines"):
        errors.append("report contains failure lines")
    expected_white = expected_games if expected_color == "white" else 0
    expected_black = expected_games if expected_color == "black" else 0
    if (results.get("koi_white") != expected_white or
            results.get("koi_black") != expected_black):
        errors.append(
            "actual Koi color counts are "
            f"white={results.get('koi_white')!r}, black={results.get('koi_black')!r}; "
            f"expected white={expected_white}, black={expected_black}"
        )


def _validate_cutechess_pgn_games(
    games: list,
    openings: dict[str, tuple[str, ...]],
    *,
    expected_color: str,
    expected_max_moves: int,
    errors: list[str],
) -> None:
    fen_to_opening = {fen: name for name, fen in _opening_fens(openings).items()}
    opening_counts: Counter[str] = Counter()
    # Cute Chess 1.5.1's GameAdjudicator::addEval returns before checking
    # -maxmoves when an engine reports no search depth. Real completed matches
    # can thus contain one extra ply from either starting side.
    max_engine_plies = 2 * expected_max_moves + 1

    for index, game in enumerate(games, 1):
        actual_koi_color = (
            "white" if game.headers.get("White") == "Koi" else
            "black" if game.headers.get("Black") == "Koi" else "missing"
        )
        if actual_koi_color != expected_color:
            errors.append(
                f"PGN game {index} has Koi as {actual_koi_color}; expected {expected_color}"
            )
        if game.errors:
            errors.append(f"PGN game {index} contains illegal or unparseable moves: {game.errors[0]}")
        result = game.headers.get("Result", "*")
        if result not in RESULTS:
            errors.append(f"PGN game {index} is unfinished or has invalid result {result!r}")
        opening_plies_in_movetext = 0
        if openings:
            opening_match = _opening_match(game, openings, fen_to_opening)
            if opening_match is None:
                errors.append(f"PGN game {index} does not match a curated opening")
            else:
                opening_name, opening_plies_in_movetext = opening_match
                opening_counts[opening_name] += 1
        ply_count = sum(1 for _ in game.mainline()) - opening_plies_in_movetext
        if ply_count < 1:
            errors.append(f"PGN game {index} has no engine moves after its opening")
        if ply_count > max_engine_plies:
            errors.append(
                f"PGN game {index} has {ply_count} plies after its opening; "
                f"expected at most {max_engine_plies}"
            )

    missing_openings = sorted(set(openings) - set(opening_counts))
    if missing_openings:
        errors.append("PGN does not cover curated openings: " + ", ".join(missing_openings))


def validate_match_artifacts(
    pgn_path: pathlib.Path | str,
    report_path: pathlib.Path | str,
    openings_path: pathlib.Path | str,
    *,
    expected_games: int,
    expected_color: str,
    expected_time_control: str,
    expected_threads: int,
    expected_max_moves: int,
    expected_opening_count: int = 32,
    expected_evaluator_mode: str | None = None,
    expected_evalfile_sha256: str | None = None,
    expected_candidate_executable_sha256: str | None = None,
    expected_package_archive_sha256: str | None = None,
    expected_source_commit: str | None = None,
) -> list[str]:
    """Return every artifact inconsistency; an empty list means the leg passed."""
    pgn_file = pathlib.Path(pgn_path)
    report_file = pathlib.Path(report_path)
    openings_file = pathlib.Path(openings_path)
    errors: list[str] = []
    report = _load_json(report_file, "stability report", errors)
    if isinstance(report, dict) and report.get("schema") == "koi-uci-match-v2":
        return _validate_uci_match(
            pgn_file,
            report,
            openings_file,
            expected_games=expected_games,
            expected_color=expected_color,
            expected_time_control=expected_time_control,
            expected_threads=expected_threads,
            expected_max_moves=expected_max_moves,
            expected_opening_count=expected_opening_count,
            expected_evaluator_mode=expected_evaluator_mode,
            expected_evalfile_sha256=expected_evalfile_sha256,
            expected_candidate_executable_sha256=expected_candidate_executable_sha256,
            expected_package_archive_sha256=expected_package_archive_sha256,
            expected_source_commit=expected_source_commit,
        )
    if isinstance(report, dict):
        _validate_package_binding(
            report,
            errors,
            expected_candidate_executable_sha256=expected_candidate_executable_sha256,
            expected_package_archive_sha256=expected_package_archive_sha256,
            expected_source_commit=expected_source_commit,
        )
    if any(value is not None for value in (
        expected_candidate_executable_sha256,
        expected_package_archive_sha256,
        expected_source_commit,
    )) and not (isinstance(report, dict) and report.get("schema") == "koi-uci-match-v2"):
        errors.append("package binding expectations require a koi-uci-match-v2 report")
    if expected_evaluator_mode is not None and isinstance(report, dict):
        errors.append("evaluator-mode attestation requires a koi-uci-match-v2 report")
    if report is not None and not isinstance(report, dict):
        errors.append("stability report root must be a JSON object")
        report = None
    openings = _read_openings(openings_file, errors) if expected_opening_count else {}
    games = _pgn_games(pgn_file, errors)

    if expected_color not in {"white", "black"}:
        errors.append("expected color must be white or black")
    if expected_games < 1:
        errors.append("expected game count must be positive")
    if len(openings) != expected_opening_count:
        errors.append(
            f"opening file has {len(openings)} valid entries; expected {expected_opening_count}"
        )
    if len(games) != expected_games:
        errors.append(f"PGN contains {len(games)} games; expected {expected_games}")

    if report is not None:
        _validate_cutechess_report(
            report,
            expected_games=expected_games,
            expected_color=expected_color,
            expected_time_control=expected_time_control,
            expected_threads=expected_threads,
            expected_max_moves=expected_max_moves,
            errors=errors,
        )
    _validate_cutechess_pgn_games(
        games,
        openings,
        expected_color=expected_color,
        expected_max_moves=expected_max_moves,
        errors=errors,
    )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", required=True, type=pathlib.Path)
    parser.add_argument("--report", required=True, type=pathlib.Path)
    parser.add_argument("--openings", required=True, type=pathlib.Path)
    parser.add_argument("--expected-games", required=True, type=int)
    parser.add_argument("--expected-color", required=True, choices=("white", "black"))
    parser.add_argument("--expected-time-control", required=True)
    parser.add_argument("--expected-threads", required=True, type=int)
    parser.add_argument("--expected-max-moves", required=True, type=int)
    parser.add_argument(
        "--expected-evaluator-mode",
        choices=sorted(EVALUATOR_MODES),
        help="require evaluator-mode attestation in a koi-uci-match-v2 report",
    )
    parser.add_argument(
        "--expected-evalfile-sha256",
        help="require the selected NNUE EvalFile hash (required for NNUE evaluator modes)",
    )
    parser.add_argument(
        "--expected-opening-count",
        type=int,
        default=32,
        help="require this many distinct opening roots; pass 0 to disable opening coverage",
    )
    parser.add_argument(
        "--expected-candidate-executable-sha256",
        help="require the packaged Koi executable SHA-256 in a koi-uci-match-v2 report",
    )
    parser.add_argument(
        "--expected-package-archive-sha256",
        help="require the package archive SHA-256 from a package binding",
    )
    parser.add_argument(
        "--expected-source-commit",
        help="require the clean packaged source commit (40- or 64-character Git SHA)",
    )
    args = parser.parse_args(argv)

    if args.expected_games < 1:
        parser.error("--expected-games must be a positive integer")
    if args.expected_threads < 1:
        parser.error("--expected-threads must be a positive integer")
    if args.expected_max_moves < 1:
        parser.error("--expected-max-moves must be a positive integer")
    if args.expected_opening_count < 0:
        parser.error("--expected-opening-count must be non-negative")
    if not args.expected_time_control.strip():
        parser.error("--expected-time-control must not be empty")
    if args.expected_evalfile_sha256 is not None and not SHA256_HEX.fullmatch(args.expected_evalfile_sha256):
        parser.error("--expected-evalfile-sha256 must contain 64 hexadecimal characters")
    if args.expected_evaluator_mode in NNUE_EVALUATOR_MODES and args.expected_evalfile_sha256 is None:
        parser.error("--expected-evalfile-sha256 is required for a nonclassical evaluator mode")
    if args.expected_evalfile_sha256 is not None and args.expected_evaluator_mode is None:
        parser.error("--expected-evaluator-mode is required with --expected-evalfile-sha256")
    if args.expected_evaluator_mode == "classical" and args.expected_evalfile_sha256 is not None:
        parser.error("classical evaluator mode does not accept --expected-evalfile-sha256")
    if (args.expected_candidate_executable_sha256 is not None and
            not SHA256_HEX.fullmatch(args.expected_candidate_executable_sha256)):
        parser.error("--expected-candidate-executable-sha256 must contain 64 hexadecimal characters")
    if (args.expected_package_archive_sha256 is not None and
            not SHA256_HEX.fullmatch(args.expected_package_archive_sha256)):
        parser.error("--expected-package-archive-sha256 must contain 64 hexadecimal characters")
    if (args.expected_source_commit is not None and
            GIT_SHA_HEX.fullmatch(args.expected_source_commit) is None):
        parser.error("--expected-source-commit must contain a 40- or 64-character Git SHA")

    errors = validate_match_artifacts(
        args.pgn,
        args.report,
        args.openings,
        expected_games=args.expected_games,
        expected_color=args.expected_color,
        expected_time_control=args.expected_time_control,
        expected_threads=args.expected_threads,
        expected_max_moves=args.expected_max_moves,
        expected_opening_count=args.expected_opening_count,
        expected_evaluator_mode=args.expected_evaluator_mode,
        expected_evalfile_sha256=args.expected_evalfile_sha256,
        expected_candidate_executable_sha256=args.expected_candidate_executable_sha256,
        expected_package_archive_sha256=args.expected_package_archive_sha256,
        expected_source_commit=args.expected_source_commit,
    )
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    schema = json.loads(args.report.read_text(encoding="utf-8-sig")).get("schema")
    limit_description = (
        f"max plies={args.expected_max_moves}" if schema == "koi-uci-match-v2"
        else (
            f"max full moves={args.expected_max_moves} "
            f"(up to {2 * args.expected_max_moves + 1} "
            "plies with one cap-check delay)"
        )
    )
    summary = (
        f"PASS: {args.expected_games} legal, completed games; "
        f"Koi {args.expected_color}; {args.expected_time_control}; "
        f"Threads={args.expected_threads}; OwnBook=false; "
        f"{limit_description}"
    )
    if args.expected_opening_count:
        summary += f"; all {args.expected_opening_count} curated openings covered"
    if args.expected_evaluator_mode is not None:
        summary += f"; evaluator={args.expected_evaluator_mode}"
        if args.expected_evalfile_sha256 is not None:
            summary += f"; EvalFile SHA-256={args.expected_evalfile_sha256.lower()}"
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
