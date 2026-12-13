"""Validate that a ``FEN;cp`` corpus uses side-to-move-relative scores.

The trainer pairs raw ``cp`` targets with side-to-move-oriented feature blocks,
and the engine reads the network output as side-to-move relative.  A corpus
whose scores are white-relative (or otherwise perspective-inconsistent) trains a
sign-broken network, so refuse to proceed unless the sampled correlation between
the score and the side-to-move material balance is strong.

Usage:
    python tools/measurement/validate_corpus_perspective.py <corpus.txt> [--sample 20000] [--threshold 0.8]
"""

from __future__ import annotations

import argparse
import math
import pathlib
import random
import sys

# ``koi_chess`` mirrors the python-chess API subset this tool needs and is
# standard-library only, so the validator runs without python-chess installed.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import koi_chess as chess
from koi_chess.board import validate_fen_fields

PIECE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
}


def material_stm(board: chess.Board) -> int:
    balance = 0
    for piece in board.piece_map().values():
        value = PIECE_CP.get(piece.piece_type, 0)
        balance += value if piece.color == chess.WHITE else -value
    return balance if board.turn == chess.WHITE else -balance


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n == 0 or len(ys) != n:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return 0.0
    return cov / (vx**0.5 * vy**0.5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=pathlib.Path)
    parser.add_argument("--sample", type=int, default=20000)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=20261006)
    args = parser.parse_args(argv)

    if args.sample < 1:
        print("validate_corpus_perspective: --sample must be at least 1", file=sys.stderr)
        return 2
    if not math.isfinite(args.threshold) or not (-1.0 <= args.threshold <= 1.0):
        print(
            "validate_corpus_perspective: --threshold must be a finite number in [-1, 1]",
            file=sys.stderr,
        )
        return 2
    if not args.corpus.exists():
        print(f"corpus not found: {args.corpus}", file=sys.stderr)
        return 2
    if not args.corpus.is_file():
        print(f"corpus is not a regular file: {args.corpus}", file=sys.stderr)
        return 2

    reservoir: list[tuple[int, int]] = []
    rng = random.Random(args.seed)
    seen = 0
    try:
        with args.corpus.open("r", encoding="utf-8-sig", errors="replace") as handle:
            for raw in handle:
                raw = raw.strip()
                if not raw or raw.startswith("#"):
                    continue
                parts = raw.split(";")
                if len(parts) < 2:
                    continue
                try:
                    score = int(parts[1])
                    turn, white_material, _ = validate_fen_fields(parts[0])
                except ValueError:
                    continue
                stm_mat = white_material if turn == chess.WHITE else -white_material
                seen += 1
                if len(reservoir) < args.sample:
                    reservoir.append((stm_mat, score))
                else:
                    j = rng.randrange(seen)
                    if j < args.sample:
                        reservoir[j] = (stm_mat, score)
    except OSError as error:
        print(f"unable to read corpus {args.corpus}: {error}", file=sys.stderr)
        return 2

    if not reservoir:
        print("no usable rows", file=sys.stderr)
        return 3

    xs = [float(mat) for mat, _ in reservoir]
    ys = [float(score) for _, score in reservoir]
    r = pearson(xs, ys)
    print(f"rows {seen} sampled {len(reservoir)}")
    print(f"pearson(stm_material, cp) {r:.4f}")
    if r < args.threshold:
        print(
            f"FAIL: side-to-move correlation {r:.4f} < {args.threshold} - the corpus "
            "scores do not look side-to-move relative; do not train on it",
            file=sys.stderr,
        )
        return 1
    print("PASS: corpus scores look side-to-move relative")
    return 0


if __name__ == "__main__":
    sys.exit(main())
