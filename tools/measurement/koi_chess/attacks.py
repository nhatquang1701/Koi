"""Precomputed attack tables and sliding-piece attack generation.

Sliding attacks use one precomputed ray per direction and the classic
nearest-blocker trick, which keeps the encoder hot path close to the
performance of table-driven implementations.
"""

from __future__ import annotations

from .core import WHITE, BLACK

# Ray order: N, S, E, W (rook rays) then NE, NW, SE, SW (bishop rays).
_DIRECTIONS = (
    (0, 1),
    (0, -1),
    (1, 0),
    (-1, 0),
    (1, 1),
    (-1, 1),
    (1, -1),
    (-1, -1),
)

ROOK_RAYS = (0, 1, 2, 3)
BISHOP_RAYS = (4, 5, 6, 7)


def _build_rays():
    rays = [[0] * 64 for _ in range(8)]
    positive = []
    for index, (file_delta, rank_delta) in enumerate(_DIRECTIONS):
        positive.append(file_delta + rank_delta * 8 > 0)
        for square in range(64):
            file_index = square & 7
            rank_index = square >> 3
            bb = 0
            file_cursor = file_index + file_delta
            rank_cursor = rank_index + rank_delta
            while 0 <= file_cursor < 8 and 0 <= rank_cursor < 8:
                bb |= 1 << (rank_cursor * 8 + file_cursor)
                file_cursor += file_delta
                rank_cursor += rank_delta
            rays[index][square] = bb
    return rays, positive


_RAYS, _POSITIVE = _build_rays()
_RAY_N = tuple(_RAYS[0])
_RAY_S = tuple(_RAYS[1])
_RAY_E = tuple(_RAYS[2])
_RAY_W = tuple(_RAYS[3])
_RAY_NE = tuple(_RAYS[4])
_RAY_NW = tuple(_RAYS[5])
_RAY_SE = tuple(_RAYS[6])
_RAY_SW = tuple(_RAYS[7])


def rook_attacks(square: int, occupied: int) -> int:
    """Return rook attacks from ``square`` against ``occupied``."""
    ray = _RAY_N[square]
    blockers = ray & occupied
    if blockers:
        first = blockers & -blockers
        attacks = (ray & (first - 1)) | first
    else:
        attacks = ray

    ray = _RAY_S[square]
    blockers = ray & occupied
    if blockers:
        first = 1 << (blockers.bit_length() - 1)
        attacks |= (ray & ~((first << 1) - 1)) | first
    else:
        attacks |= ray

    ray = _RAY_E[square]
    blockers = ray & occupied
    if blockers:
        first = blockers & -blockers
        attacks |= (ray & (first - 1)) | first
    else:
        attacks |= ray

    ray = _RAY_W[square]
    blockers = ray & occupied
    if blockers:
        first = 1 << (blockers.bit_length() - 1)
        attacks |= (ray & ~((first << 1) - 1)) | first
    else:
        attacks |= ray

    return attacks


def bishop_attacks(square: int, occupied: int) -> int:
    """Return bishop attacks from ``square`` against ``occupied``."""
    ray = _RAY_NE[square]
    blockers = ray & occupied
    if blockers:
        first = blockers & -blockers
        attacks = (ray & (first - 1)) | first
    else:
        attacks = ray

    ray = _RAY_NW[square]
    blockers = ray & occupied
    if blockers:
        first = blockers & -blockers
        attacks |= (ray & (first - 1)) | first
    else:
        attacks |= ray

    ray = _RAY_SE[square]
    blockers = ray & occupied
    if blockers:
        first = 1 << (blockers.bit_length() - 1)
        attacks |= (ray & ~((first << 1) - 1)) | first
    else:
        attacks |= ray

    ray = _RAY_SW[square]
    blockers = ray & occupied
    if blockers:
        first = 1 << (blockers.bit_length() - 1)
        attacks |= (ray & ~((first << 1) - 1)) | first
    else:
        attacks |= ray

    return attacks


def sliding_attacks(square: int, occupied: int, ray_indices) -> int:
    """Return the attacks of a sliding piece along the given ray group."""
    if ray_indices is ROOK_RAYS:
        return rook_attacks(square, occupied)
    if ray_indices is BISHOP_RAYS:
        return bishop_attacks(square, occupied)
    attacks = 0
    for index in ray_indices:
        ray = _RAYS[index][square]
        blockers = ray & occupied
        if blockers:
            if _POSITIVE[index]:
                first = blockers & -blockers
                attacks |= (ray & (first - 1)) | first
            else:
                first = 1 << (blockers.bit_length() - 1)
                attacks |= (ray & ~((first << 1) - 1)) | first
        else:
            attacks |= ray
    return attacks


def _build_step_tables():
    knights = [0] * 64
    kings = [0] * 64
    pawns = {WHITE: [0] * 64, BLACK: [0] * 64}
    knight_deltas = (
        (1, 2),
        (2, 1),
        (2, -1),
        (1, -2),
        (-1, -2),
        (-2, -1),
        (-2, 1),
        (-1, 2),
    )
    king_deltas = (
        (0, 1),
        (1, 0),
        (0, -1),
        (-1, 0),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    )
    for square in range(64):
        file_index = square & 7
        rank_index = square >> 3
        for file_delta, rank_delta in knight_deltas:
            file_cursor = file_index + file_delta
            rank_cursor = rank_index + rank_delta
            if 0 <= file_cursor < 8 and 0 <= rank_cursor < 8:
                knights[square] |= 1 << (rank_cursor * 8 + file_cursor)
        for file_delta, rank_delta in king_deltas:
            file_cursor = file_index + file_delta
            rank_cursor = rank_index + rank_delta
            if 0 <= file_cursor < 8 and 0 <= rank_cursor < 8:
                kings[square] |= 1 << (rank_cursor * 8 + file_cursor)
        for file_delta in (-1, 1):
            file_cursor = file_index + file_delta
            if 0 <= file_cursor < 8:
                rank_cursor = rank_index + 1
                if rank_cursor < 8:
                    pawns[WHITE][square] |= 1 << (rank_cursor * 8 + file_cursor)
                rank_cursor = rank_index - 1
                if rank_cursor >= 0:
                    pawns[BLACK][square] |= 1 << (rank_cursor * 8 + file_cursor)
    return knights, kings, pawns


KNIGHT_ATTACKS, KING_ATTACKS, PAWN_ATTACKS = _build_step_tables()
