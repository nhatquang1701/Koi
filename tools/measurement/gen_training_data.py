"""Generate Stockfish-labeled NNUE training data for Koi.

Two stages, both parallelised across worker threads:

  1. games     - play Stockfish self-play (and optional noisy random) games,
                 extract every position into a deduplicated ``FEN;result`` list
                 where result is the white-relative game outcome (1.0/0.5/0.0).
  2. label     - score each FEN with Stockfish at a fixed depth and write
                 ``FEN;cp;best_move;result`` rows (cp is from the side to move).

The output is consumed by ``train_nnue_koi.py`` directly or through
``koi_dataset.py``, and by ``tools/nnue/to_bullet.py`` for Bullet training.  The
trailing result field is optional for those readers: they split on ``;`` and
read the leading fields, so corpora without results keep working.
Everything is resumable: position dumps are appended and the labeler skips
already-labeled FENs when ``--resume`` is given.

Usage:
  python tools/measurement/gen_training_data.py all --positions artifacts/training/positions.txt
      --output artifacts/training/labels.txt --workers 3 --games 20000 --label-depth 8
"""

from __future__ import annotations

import argparse
import os
import queue
import random
import shutil
import sys
import threading
import time
from pathlib import Path

import koi_chess as chess
from koi_chess.board import validate_fen_fields

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "support"))
from unittest_progress import format_progress_eta  # noqa: E402

_VENDORED_STOCKFISH = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "stockfish-19"
    / "stockfish-windows-x86-64-universal"
    / "stockfish"
    / "stockfish-windows-x86-64-universal.exe"
)


def _default_stockfish_path() -> Path:
    """The vendored Windows build, or the system ``stockfish`` elsewhere."""
    if os.name == "nt":
        return _VENDORED_STOCKFISH
    found = shutil.which("stockfish")
    return Path(found) if found else _VENDORED_STOCKFISH


DEFAULT_STOCKFISH = _default_stockfish_path()

# Positions with absurd material or book-like shallow plies are skipped.
MIN_PLIES = 6
MAX_PLIES = 140
MAX_ABS_CP = 4000


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def move_weight(board: chess.Board, move: chess.Move) -> int:
    """Weight a noisy playout choice towards captures, checks, and promotions."""
    weight = 1
    if board.is_capture(move):
        weight += 3
    if board.gives_check(move):
        weight += 2
    if move.promotion:
        weight += 4
    return weight


def game_result(board: chess.Board) -> str:
    """White-relative outcome of a finished game as ``1.0``/``0.5``/``0.0``."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return "0.5"
    return "1.0" if outcome.winner == chess.WHITE else "0.0"


def position_key(board: chess.Board) -> str:
    """Position identity for deduplication (the first four FEN fields)."""
    return " ".join(board.fen().split(" ")[:4])


def load_seen_positions(path: Path) -> set[str]:
    """Seed the position-dedup set from an existing positions file (--resume)."""
    seen: set[str] = set()
    if not path.exists():
        return seen
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            fen = line.split(";", 1)[0]
            if not fen:
                continue
            try:
                _, _, is_canonical = validate_fen_fields(fen)
                if is_canonical:
                    seen.add(" ".join(fen.split()[:4]))
                else:
                    seen.add(position_key(chess.Board(fen)))
            except ValueError:
                continue
    return seen


def load_labeled_fens(path: Path) -> set[str]:
    """Read FENs already present in a labels file (--resume)."""
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            parts = line.strip().split(";")
            if parts and parts[0]:
                done.add(parts[0])
    return done


class Labeler:
    """One Stockfish process owned by one worker thread."""

    def __init__(self, engine_path: Path, depth: int, hash_mb: int, threads: int = 1) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
        try:
            self.engine.configure({"Threads": threads, "Hash": hash_mb, "UCI_ShowWDL": False})
        except BaseException:
            self.close()
            raise
        self.depth = depth
        self.limit = chess.engine.Limit(depth=depth)

    def label(self, board: chess.Board) -> tuple[int, str] | None:
        try:
            info = self.engine.analyse(board, self.limit)
        except chess.engine.EngineTerminatedError:
            raise
        raw_score = info.get("score")
        if raw_score is None:
            return None
        score = raw_score.pov(board.turn)
        if score.is_mate():
            return None
        cp = score.score()
        if cp is None or abs(cp) > MAX_ABS_CP:
            return None
        pv = info.get("pv") or []
        best = pv[0].uci() if pv else None
        if best is None:
            return None
        return cp, best

    def best_move(self, board: chess.Board, depth: int) -> chess.Move:
        result = self.engine.play(board, chess.engine.Limit(depth=depth))
        if result.move is None:
            raise chess.engine.EngineError("Stockfish returned no move")
        return result.move

    def close(self) -> None:
        try:
            self.engine.quit()
        except chess.engine.EngineTerminatedError:
            pass


def play_games(
    args: argparse.Namespace,
    positions_fh,
    seen: set[str],
    counters: dict,
    worker_index: int = 0,
) -> None:
    rng = random.Random(args.seed + worker_index)
    labeler: Labeler | None = Labeler(
        args.stockfish, depth=args.game_depth, hash_mb=args.game_hash, threads=1
    )
    consecutive_crashes = 0
    try:
        while True:
            with counters["lock"]:
                if counters["games_done"] >= counters["games_target"]:
                    break
                counters["games_done"] += 1
                game_number = counters["games_done"]
            board = chess.Board()
            opening_plies = rng.randint(2, 8)
            for _ in range(opening_plies):
                if board.is_game_over(claim_draw=False):
                    break
                board.push(rng.choice(list(board.legal_moves)))
            positions: list[str] = []
            plies = opening_plies
            aborted = False
            while not board.is_game_over(claim_draw=False) and plies < MAX_PLIES:
                try:
                    move = labeler.best_move(board, args.game_depth)
                    consecutive_crashes = 0
                except chess.engine.EngineTerminatedError as exc:
                    aborted = True
                    consecutive_crashes += 1
                    labeler.close()
                    labeler = None
                    if consecutive_crashes >= 3:
                        raise chess.engine.EngineTerminatedError(
                            f"game worker engine terminated repeatedly: {exc}"
                        ) from exc
                    labeler = Labeler(
                        args.stockfish,
                        depth=args.game_depth,
                        hash_mb=args.game_hash,
                        threads=1,
                    )
                    break
                except chess.engine.EngineError:
                    aborted = True
                    break
                board.push(move)
                plies += 1
                if plies >= MIN_PLIES and not board.is_game_over(claim_draw=False):
                    positions.append(board.fen())
            if not aborted:
                with counters["lock"]:
                    result = game_result(board)
                    for fen_str in positions:
                        key = " ".join(fen_str.split(" ")[:4])
                        if key in seen:
                            continue
                        seen.add(key)
                        positions_fh.write(f"{fen_str};{result}\n")
                        counters["positions"] += 1
            if game_number % 25 == 0:
                with counters["lock"]:
                    total = counters["positions"]
                    elapsed = max(1e-6, time.time() - counters["start"])
                    rate = counters["positions"] / elapsed
                    eta = format_progress_eta(
                        game_number, counters["games_target"], elapsed
                    )
                log(
                    f"games {game_number}/{counters['games_target']} "
                    f"positions {total} ({rate:.0f}/s) | {eta}"
                )
    finally:
        if labeler is not None:
            labeler.close()


def noise_games(
    args: argparse.Namespace,
    positions_fh,
    seen: set[str],
    counters: dict,
    worker_index: int = 0,
) -> None:
    """Random-ish playouts biased towards captures and checks for tactical coverage."""
    rng = random.Random(args.seed ^ 0x5F3759DF ^ worker_index)
    while True:
        with counters["lock"]:
            if counters["games_done"] >= counters["games_target"]:
                break
            counters["games_done"] += 1
        board = chess.Board()
        plies = 0
        positions: list[str] = []
        while not board.is_game_over(claim_draw=False) and plies < MAX_PLIES:
            moves = list(board.legal_moves)
            if not moves:
                break
            weighted: list[chess.Move] = []
            for move in moves:
                weighted.extend([move] * move_weight(board, move))
            board.push(rng.choice(weighted))
            plies += 1
            if plies >= MIN_PLIES and not board.is_game_over(claim_draw=False):
                positions.append(board.fen())
        with counters["lock"]:
            result = game_result(board)
            for fen_str in positions:
                key = " ".join(fen_str.split(" ")[:4])
                if key in seen:
                    continue
                seen.add(key)
                positions_fh.write(f"{fen_str};{result}\n")
                counters["positions"] += 1
    log("noise game worker finished")


def _same_path(left: Path, right: Path) -> bool:
    try:
        return os.path.normcase(str(left.resolve(strict=False))) == os.path.normcase(
            str(right.resolve(strict=False))
        )
    except OSError:
        return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def run_games_stage(args: argparse.Namespace) -> int:
    path = Path(args.positions)
    if path.exists() and not path.is_file():
        print(f"Positions path is not a regular file: {path}", file=sys.stderr)
        return 2
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"gen_training_data: cannot create positions directory for {path}: {exc}", file=sys.stderr)
        return 2
    seen: set[str] = set()
    if args.resume:
        try:
            seen = load_seen_positions(path)
        except OSError as exc:
            print(f"gen_training_data: cannot read positions file {path}: {exc}", file=sys.stderr)
            return 2
        if seen:
            log(f"resume: seeded {len(seen)} existing positions")
    counters = {
        "games_done": 0,
        "games_target": 0,
        "positions": 0,
        "start": time.time(),
        "lock": threading.Lock(),
    }
    errors: list[BaseException] = []

    def _run_worker(fn, worker_index: int, positions_fh) -> None:
        try:
            fn(args, positions_fh, seen, counters, worker_index)
        except BaseException as exc:  # pragma: no cover - surfaced via return code
            with counters["lock"]:
                errors.append(exc)

    noise_target = int(args.games * args.noise_fraction)
    engine_target = args.games - noise_target
    try:
        positions_handle = path.open("a", encoding="utf-8", newline="\n")
    except OSError as exc:
        print(f"gen_training_data: cannot open positions file {path}: {exc}", file=sys.stderr)
        return 2
    with positions_handle as positions_fh:
        if engine_target > 0:
            counters["games_done"] = 0
            counters["games_target"] = engine_target
            workers = max(1, min(args.workers, engine_target))
            engine_threads = [
                threading.Thread(
                    target=_run_worker,
                    args=(play_games, worker_index, positions_fh),
                    daemon=False,
                )
                for worker_index in range(workers)
            ]
            for thread in engine_threads:
                thread.start()
            for thread in engine_threads:
                thread.join()
        if noise_target > 0 and not errors:
            counters["games_done"] = 0
            counters["games_target"] = noise_target
            noise_threads = [
                threading.Thread(
                    target=_run_worker,
                    args=(noise_games, worker_index, positions_fh),
                    daemon=False,
                )
                for worker_index in range(max(1, min(args.workers, noise_target)))
            ]
            for thread in noise_threads:
                thread.start()
            for thread in noise_threads:
                thread.join()
    if errors:
        print(f"gen_training_data: games worker failed: {errors[0]}", file=sys.stderr)
        return 1
    log(f"positions written to {path} (total {counters['positions']})")
    return 0


def _load_positions_file(positions_path: Path) -> list[tuple[str, str | None]]:
    rows: list[tuple[str, str | None]] = []
    with positions_path.open(encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(";", 1)
            if not parts[0]:
                continue
            outcome = parts[1].strip() if len(parts) > 1 else ""
            rows.append((parts[0], outcome or None))
    return rows


def _label_fen_with_restart(
    fen: str,
    labeler: Labeler,
    consecutive_crashes: int,
    args: argparse.Namespace,
) -> tuple[tuple[int, str] | None, Labeler, int]:
    try:
        board = chess.Board(fen)
    except ValueError:
        return None, labeler, consecutive_crashes
    try:
        return labeler.label(board), labeler, 0
    except chess.engine.EngineTerminatedError as exc:
        consecutive_crashes += 1
        labeler.close()
        if consecutive_crashes >= 3:
            raise chess.engine.EngineTerminatedError(
                f"labeler engine terminated repeatedly: {exc}"
            ) from exc
        restarted = Labeler(
            args.stockfish,
            depth=args.label_depth,
            hash_mb=args.label_hash,
            threads=1,
        )
        return None, restarted, consecutive_crashes


def run_label_stage(args: argparse.Namespace) -> int:
    positions_path = Path(args.positions)
    if not positions_path.is_file():
        print(f"Positions file not found: {positions_path}", file=sys.stderr)
        return 2
    output_path = Path(args.output)
    if output_path.exists() and not output_path.is_file():
        print(f"Output path is not a regular file: {output_path}", file=sys.stderr)
        return 2
    if _same_path(positions_path, output_path):
        print(f"Positions and output paths must differ: {output_path}", file=sys.stderr)
        return 2
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = _load_positions_file(positions_path)
    except OSError as exc:
        print(f"gen_training_data: cannot prepare label stage: {exc}", file=sys.stderr)
        return 2
    log(f"loaded {len(rows)} positions")

    done: set[str] = set()
    if args.resume:
        try:
            done = load_labeled_fens(output_path)
        except OSError as exc:
            print(f"gen_training_data: cannot read existing labels {output_path}: {exc}", file=sys.stderr)
            return 2
        if done:
            log(f"resume: {len(done)} positions already labeled")

    work: queue.Queue[tuple[str, str | None] | None] = queue.Queue()
    pending = 0
    for fen, outcome in rows:
        if fen in done:
            continue
        work.put((fen, outcome))
        pending += 1
    for _ in range(args.workers):
        work.put(None)

    counters = {"labeled": 0, "skipped": 0, "start": time.time(), "lock": threading.Lock()}
    errors: list[BaseException] = []
    abort_event = threading.Event()
    writer_lock = threading.Lock()
    target = args.limit if args.limit > 0 else len(rows)
    label_target = min(target, pending)

    try:
        output_handle = output_path.open("a", encoding="utf-8", newline="\n", buffering=1)
    except OSError as exc:
        print(f"gen_training_data: cannot open output file {output_path}: {exc}", file=sys.stderr)
        return 2
    with output_handle as output_fh:
        if pending == 0:
            log(f"labeled 0 positions (0 skipped); wrote {output_path}")
            return 0
        def worker() -> None:
            labeler: Labeler | None = None
            try:
                labeler = Labeler(
                    args.stockfish, depth=args.label_depth, hash_mb=args.label_hash, threads=1
                )
                consecutive_crashes = 0
                while not abort_event.is_set():
                    item = work.get()
                    if item is None:
                        break
                    fen, outcome = item
                    with counters["lock"]:
                        if counters["labeled"] >= target:
                            work.task_done()
                            break
                    result, labeler, consecutive_crashes = _label_fen_with_restart(
                        fen, labeler, consecutive_crashes, args
                    )
                    if result is None:
                        with counters["lock"]:
                            counters["skipped"] += 1
                    else:
                        cp, best = result
                        suffix = f";{outcome}" if outcome else ""
                        should_write = False
                        log_msg: str | None = None
                        with counters["lock"]:
                            if counters["labeled"] < target:
                                counters["labeled"] += 1
                                should_write = True
                                if counters["labeled"] % 5000 == 0:
                                    elapsed = time.time() - counters["start"]
                                    rate = counters["labeled"] / max(1e-6, elapsed)
                                    eta = format_progress_eta(
                                        counters["labeled"], label_target, elapsed
                                    )
                                    log_msg = (
                                        f"labeled {counters['labeled']}/{label_target} "
                                        f"({rate:.0f}/s) | {eta}"
                                    )
                        if should_write:
                            with writer_lock:
                                output_fh.write(f"{fen};{cp};{best}{suffix}\n")
                        if log_msg is not None:
                            log(log_msg)
                    work.task_done()
            except BaseException as exc:
                with counters["lock"]:
                    errors.append(exc)
                abort_event.set()
            finally:
                if labeler is not None:
                    labeler.close()

        threads = [threading.Thread(target=worker, daemon=False) for _ in range(args.workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    if errors:
        print(f"gen_training_data: label worker failed: {errors[0]}", file=sys.stderr)
        return 1
    log(f"labeled {counters['labeled']} positions ({counters['skipped']} skipped); wrote {output_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("games", "label", "all"))
    parser.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)
    parser.add_argument("--positions", type=Path, default=Path("artifacts/training/positions.txt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/training/labels.txt"))
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--noise-fraction", type=float, default=0.15)
    parser.add_argument("--game-depth", type=int, default=4)
    parser.add_argument("--game-hash", type=int, default=16)
    parser.add_argument("--label-depth", type=int, default=9)
    parser.add_argument("--label-hash", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.games < 1:
        parser.error("--games must be >= 1")
    if args.game_depth < 1 or args.label_depth < 1:
        parser.error("--game-depth and --label-depth must be >= 1")
    if args.game_hash < 1 or args.label_hash < 1:
        parser.error("--game-hash and --label-hash must be >= 1")
    if not (0.0 <= args.noise_fraction <= 1.0):
        parser.error("--noise-fraction must be between 0.0 and 1.0")
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if not args.stockfish.is_file():
        print(f"Stockfish binary not found: {args.stockfish}", file=sys.stderr)
        return 2
    if args.stage in ("games", "all") and _same_path(Path(args.positions), Path(args.stockfish)):
        print(f"Positions output must not overwrite --stockfish: {args.positions}", file=sys.stderr)
        return 2
    if args.stage in ("label", "all") and _same_path(Path(args.output), Path(args.stockfish)):
        print(f"Labels output must not overwrite --stockfish: {args.output}", file=sys.stderr)
        return 2
    if args.stage in ("label", "all") and _same_path(Path(args.positions), Path(args.output)):
        print(f"Positions and output paths must differ: {args.output}", file=sys.stderr)
        return 2
    if args.stage == "games":
        return run_games_stage(args)
    if args.stage == "label":
        return run_label_stage(args)
    code = run_games_stage(args)
    if code != 0:
        return code
    return run_label_stage(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
