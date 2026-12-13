"""Bitboard board state, move generation, SAN and game termination rules.

This is the workhorse of the koi_chess compatibility library.  Positions are
stored as twelve piece bitboards plus castling rights, en passant square and
clocks; move generation is pseudo-legal generation followed by an apply/undo
legality filter, and SAN is generated from the legal move list.
"""

from __future__ import annotations

import enum
import re

from .attacks import (
    BISHOP_RAYS,
    KING_ATTACKS,
    KNIGHT_ATTACKS,
    PAWN_ATTACKS,
    ROOK_RAYS,
    bishop_attacks,
    rook_attacks,
    sliding_attacks,
)
from .core import (
    BB_DARK_SQUARES,
    BB_LIGHT_SQUARES,
    BB_RANK_1,
    BB_RANK_2,
    BB_RANK_3,
    BB_RANK_6,
    BB_RANK_7,
    BB_RANK_8,
    BB_SQUARES,
    BISHOP,
    BLACK,
    KING,
    KNIGHT,
    PAWN,
    PIECE_CACHE,
    PIECE_SYMBOLS,
    PIECE_TYPES,
    QUEEN,
    ROOK,
    WHITE,
    Move,
    Piece,
    bit_scan,
    iter_bits,
    parse_square,
    square_file,
    square_name,
    square_rank,
)

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

_PIECE_BB_NAMES = {
    PAWN: "pawns",
    KNIGHT: "knights",
    BISHOP: "bishops",
    ROOK: "rooks",
    QUEEN: "queens",
    KING: "kings",
}
_PIECE_CHARS = {PAWN: "p", KNIGHT: "n", BISHOP: "b", ROOK: "r", QUEEN: "q", KING: "k"}
_CHAR_PIECES = {char: piece_type for piece_type, char in _PIECE_CHARS.items()}
_FEN_PIECE_MAP = {
    "P": (PAWN, WHITE),
    "N": (KNIGHT, WHITE),
    "B": (BISHOP, WHITE),
    "R": (ROOK, WHITE),
    "Q": (QUEEN, WHITE),
    "K": (KING, WHITE),
    "p": (PAWN, BLACK),
    "n": (KNIGHT, BLACK),
    "b": (BISHOP, BLACK),
    "r": (ROOK, BLACK),
    "q": (QUEEN, BLACK),
    "k": (KING, BLACK),
}
_FEN_DIGIT_MAP = {str(d): d for d in range(1, 9)}
_CASTLING_FLAG_MAP = {
    "K": 1 << 7,
    "Q": 1 << 0,
    "k": 1 << 63,
    "q": 1 << 56,
}
_CANONICAL_CASTLING = frozenset(
    {
        "-",
        "K",
        "Q",
        "k",
        "q",
        "KQ",
        "Kk",
        "Kq",
        "Qk",
        "Qq",
        "kq",
        "KQk",
        "KQq",
        "Kkq",
        "Qkq",
        "KQkq",
    }
)
_MATERIAL_CHAR_CP = {
    "P": 100,
    "N": 320,
    "B": 330,
    "R": 500,
    "Q": 900,
    "K": 0,
    "p": -100,
    "n": -320,
    "b": -330,
    "r": -500,
    "q": -900,
    "k": 0,
}


def validate_fen_fields(fen: str) -> tuple[bool, int, bool]:
    """Validate FEN syntax identically to ``Board.set_fen`` without allocating a Board.

    Returns ``(turn, white_material_cp, is_canonical_no_ep)`` where
    ``is_canonical_no_ep`` is True iff ``Board(fen).fen()`` equals ``" ".join(fen.split())``.
    Raises ``ValueError`` on any malformed FEN.
    """
    if not isinstance(fen, str):
        raise ValueError(f"expected a fen string, got {fen!r}")
    parts = fen.split()
    nparts = len(parts)
    if nparts == 0:
        raise ValueError("empty fen")
    if nparts > 6:
        raise ValueError("expected fen to have at most 6 fields")

    board_part = parts[0]
    rows = board_part.split("/")
    if len(rows) != 8:
        raise ValueError(f"expected 8 rows in the board part of the fen: {board_part!r}")
    digit_map = _FEN_DIGIT_MAP
    mat_map = _MATERIAL_CHAR_CP
    white_material = 0
    adjacent_digits = False
    for row_index, row in enumerate(rows):
        file_index = 0
        prev_digit = False
        for char in row:
            step = digit_map.get(char)
            if step is not None:
                if prev_digit:
                    adjacent_digits = True
                prev_digit = True
                file_index += step
                if file_index > 8:
                    raise ValueError(
                        f"too many files in the board part of the fen: {board_part!r}"
                    )
                continue
            val = mat_map.get(char)
            if val is not None:
                prev_digit = False
                if file_index > 7:
                    raise ValueError(
                        f"too many files in the board part of the fen: {board_part!r}"
                    )
                white_material += val
                file_index += 1
                continue
            raise ValueError(f"invalid piece character in the fen: {char!r}")
        if file_index != 8:
            raise ValueError(
                f"expected 8 files in rank {row_index + 1} of the fen: {board_part!r}"
            )

    turn_part = parts[1] if nparts > 1 else "w"
    if turn_part == "w":
        turn = WHITE
    elif turn_part == "b":
        turn = BLACK
    else:
        raise ValueError(f"expected 'w' or 'b' for turn, got {turn_part!r}")

    castling_part = parts[2] if nparts > 2 else "-"
    if castling_part != "-":
        rights = 0
        flag_map = _CASTLING_FLAG_MAP
        for char in castling_part:
            flag = flag_map.get(char)
            if flag is None or (rights & flag):
                raise ValueError(f"invalid castling rights: {castling_part!r}")
            rights |= flag

    ep_part = parts[3] if nparts > 3 else "-"
    if ep_part != "-":
        parse_square(ep_part)

    halfmove_part = parts[4] if nparts > 4 else "0"
    if not (halfmove_part.isascii() and halfmove_part.isdigit()):
        raise ValueError(f"expected a halfmove clock, got {halfmove_part!r}")

    fullmove_part = parts[5] if nparts > 5 else "1"
    if not (fullmove_part.isascii() and fullmove_part.isdigit()):
        raise ValueError(f"expected a fullmove number, got {fullmove_part!r}")
    if int(fullmove_part) < 1:
        raise ValueError("expected a positive fullmove number")

    is_canonical_no_ep = (
        nparts == 6
        and not adjacent_digits
        and ep_part == "-"
        and castling_part in _CANONICAL_CASTLING
        and (halfmove_part == "0" or halfmove_part[0] != "0")
        and fullmove_part[0] != "0"
    )
    return turn, white_material, is_canonical_no_ep

_A1, _H1, _A8, _H8 = 0, 7, 56, 63
_E1, _F1, _G1, _D1, _C1, _B1 = 4, 5, 6, 3, 2, 1
_E8, _F8, _G8, _D8, _C8, _B8 = 60, 61, 62, 59, 58, 57

WHITE_OO = BB_SQUARES[_H1]
WHITE_OOO = BB_SQUARES[_A1]
BLACK_OO = BB_SQUARES[_H8]
BLACK_OOO = BB_SQUARES[_A8]
ALL_CASTLING_RIGHTS = WHITE_OO | WHITE_OOO | BLACK_OO | BLACK_OOO


def _build_castling_masks():
    masks = []
    for square in range(64):
        mask = ALL_CASTLING_RIGHTS
        if square == _H1:
            mask &= ~WHITE_OO
        if square == _A1:
            mask &= ~WHITE_OOO
        if square == _H8:
            mask &= ~BLACK_OO
        if square == _A8:
            mask &= ~BLACK_OOO
        masks.append(mask)
    return tuple(masks)


_CASTLING_MASKS = _build_castling_masks()

_SAN_SUFFIX_RE = re.compile(r"[+#]+$")
_SAN_GLYPH_RE = re.compile(r"[!?]+$")
_SAN_EP_RE = re.compile(r"\s*e\.?\s*p\.?\s*$", re.IGNORECASE)
_SAN_TRAILING_RE = re.compile(r"(?:\s*e\.?\s*p\.?|[+#!?])+\s*$", re.IGNORECASE)
_SAN_MOVE_RE = re.compile(
    r"^(?P<piece>[NBRQK])?(?P<from_file>[a-h])?(?P<from_rank>[1-8])?"
    r"(?P<sep>[x\-])?(?P<to>[a-h][1-8])(?:=?(?P<promo>[NBRQnbrq]))?$"
)
_SAN_PIECE_MAP = {"N": KNIGHT, "B": BISHOP, "R": ROOK, "Q": QUEEN, "K": KING}
_SAN_PROMO_MAP = {"n": KNIGHT, "b": BISHOP, "r": ROOK, "q": QUEEN}


class Termination(enum.Enum):
    """The way a game ended, matching the python-chess enumeration values."""

    CHECKMATE = 1
    STALEMATE = 2
    INSUFFICIENT_MATERIAL = 3
    SEVENTYFIVE_MOVES = 4
    FIVEFOLD_REPETITION = 5
    FIFTY_MOVES = 6
    THREEFOLD_REPETITION = 7


class Outcome:
    """The result of a finished game."""

    __slots__ = ("termination", "winner")

    def __init__(self, termination: Termination, winner):
        self.termination = termination
        self.winner = winner

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Outcome):
            return NotImplemented
        return self.termination == other.termination and self.winner == other.winner

    def __hash__(self) -> int:
        return hash((self.termination, self.winner))

    def __repr__(self) -> str:
        return f"Outcome(termination={self.termination!r}, winner={self.winner!r})"


class Board:
    """A chess position with reversible history, mirroring python-chess usage."""

    def __init__(self, fen: str | None = None):
        self.pawns = [0, 0]
        self.knights = [0, 0]
        self.bishops = [0, 0]
        self.rooks = [0, 0]
        self.queens = [0, 0]
        self.kings = [0, 0]
        self._piece_bbs = (
            None,
            self.pawns,
            self.knights,
            self.bishops,
            self.rooks,
            self.queens,
            self.kings,
        )
        self.occupied_co = [0, 0]
        self.turn = WHITE
        self.castling_rights = 0
        self.ep_square = None
        self.halfmove_clock = 0
        self.fullmove_number = 1
        self.move_stack = []
        self._undo_stack = []
        self._key_stack = []
        self.set_fen(STARTING_FEN if fen is None else fen)

    # -- piece access ------------------------------------------------------

    def _add_piece(self, square: int, color: bool, piece_type: int) -> None:
        bb = BB_SQUARES[square]
        self._piece_bbs[piece_type][color] |= bb
        self.occupied_co[color] |= bb

    def _remove_piece(self, square: int, color: bool, piece_type: int) -> None:
        bb = BB_SQUARES[square]
        self._piece_bbs[piece_type][color] &= ~bb
        self.occupied_co[color] &= ~bb

    def _piece_type_at(self, square: int):
        bb = BB_SQUARES[square]
        if not (self.occupied_co[WHITE] | self.occupied_co[BLACK]) & bb:
            return None
        if (self.pawns[WHITE] | self.pawns[BLACK]) & bb:
            return PAWN
        if (self.knights[WHITE] | self.knights[BLACK]) & bb:
            return KNIGHT
        if (self.bishops[WHITE] | self.bishops[BLACK]) & bb:
            return BISHOP
        if (self.rooks[WHITE] | self.rooks[BLACK]) & bb:
            return ROOK
        if (self.queens[WHITE] | self.queens[BLACK]) & bb:
            return QUEEN
        if (self.kings[WHITE] | self.kings[BLACK]) & bb:
            return KING
        return None

    def piece_at(self, square: int) -> Piece | None:
        bb = BB_SQUARES[square]
        if self.occupied_co[WHITE] & bb:
            color = WHITE
        elif self.occupied_co[BLACK] & bb:
            color = BLACK
        else:
            return None
        piece_bbs = self._piece_bbs
        for piece_type in PIECE_TYPES:
            if piece_bbs[piece_type][color] & bb:
                return PIECE_CACHE[color][piece_type]
        return None

    def piece_map(self) -> dict:
        result = {}
        piece_bbs = self._piece_bbs
        for color in (WHITE, BLACK):
            cache_row = PIECE_CACHE[color]
            for piece_type in PIECE_TYPES:
                bb = piece_bbs[piece_type][color]
                piece = cache_row[piece_type]
                while bb:
                    lsb = bb & -bb
                    bb ^= lsb
                    result[lsb.bit_length() - 1] = piece
        return result

    def king(self, color: bool):
        bb = self.kings[color] & self.occupied_co[color]
        return bit_scan(bb) if bb else None

    @property
    def occupied(self) -> int:
        return self.occupied_co[WHITE] | self.occupied_co[BLACK]

    def ply(self) -> int:
        return len(self.move_stack)

    # -- fen ---------------------------------------------------------------

    def board_fen(self) -> str:
        rows = []
        for rank_index in range(7, -1, -1):
            row = []
            empty = 0
            for file_index in range(8):
                piece = self.piece_at(rank_index * 8 + file_index)
                if piece is None:
                    empty += 1
                    continue
                if empty:
                    row.append(str(empty))
                    empty = 0
                row.append(piece.symbol())
            if empty:
                row.append(str(empty))
            rows.append("".join(row))
        return "/".join(rows)

    def castling_xfen(self) -> str:
        parts = []
        if self.castling_rights & WHITE_OO:
            parts.append("K")
        if self.castling_rights & WHITE_OOO:
            parts.append("Q")
        if self.castling_rights & BLACK_OO:
            parts.append("k")
        if self.castling_rights & BLACK_OOO:
            parts.append("q")
        return "".join(parts) if parts else "-"

    def fen(self) -> str:
        ep_part = "-"
        if self.ep_square is not None and self.has_legal_en_passant():
            ep_part = square_name(self.ep_square)
        turn_part = "w" if self.turn == WHITE else "b"
        return (
            f"{self.board_fen()} {turn_part} {self.castling_xfen()} {ep_part} "
            f"{self.halfmove_clock} {self.fullmove_number}"
        )

    @staticmethod
    def _parse_board_fen(board_part: str) -> tuple[list[list[int]], list[int]]:
        bitboards = [[0, 0] for _ in range(7)]
        occupied_co = [0, 0]
        rows = board_part.split("/")
        if len(rows) != 8:
            raise ValueError(f"expected 8 rows in the board part of the fen: {board_part!r}")
        piece_map = _FEN_PIECE_MAP
        digit_map = _FEN_DIGIT_MAP
        bb_squares = BB_SQUARES
        for row_index, row in enumerate(rows):
            rank_base = (7 - row_index) * 8
            file_index = 0
            for char in row:
                step = digit_map.get(char)
                if step is not None:
                    file_index += step
                    if file_index > 8:
                        raise ValueError(
                            f"too many files in the board part of the fen: {board_part!r}"
                        )
                    continue
                entry = piece_map.get(char)
                if entry is not None:
                    if file_index > 7:
                        raise ValueError(
                            f"too many files in the board part of the fen: {board_part!r}"
                        )
                    piece_type, color = entry
                    bb = bb_squares[rank_base + file_index]
                    bitboards[piece_type][color] |= bb
                    occupied_co[color] |= bb
                    file_index += 1
                    continue
                raise ValueError(f"invalid piece character in the fen: {char!r}")
            if file_index != 8:
                raise ValueError(
                    f"expected 8 files in rank {row_index + 1} of the fen: {board_part!r}"
                )
        return bitboards, occupied_co

    @staticmethod
    def _parse_castling(castling_part: str) -> int:
        if castling_part == "-":
            return 0
        rights = 0
        flag_map = _CASTLING_FLAG_MAP
        for char in castling_part:
            flag = flag_map.get(char)
            if flag is None or (rights & flag):
                raise ValueError(f"invalid castling rights: {castling_part!r}")
            rights |= flag
        return rights

    @staticmethod
    def _parse_en_passant(ep_part: str) -> int | None:
        if ep_part == "-":
            return None
        try:
            return parse_square(ep_part)
        except ValueError:
            raise ValueError(f"invalid en passant square: {ep_part!r}") from None

    def set_fen(self, fen: str) -> None:
        if not isinstance(fen, str):
            raise ValueError(f"expected a fen string, got {fen!r}")
        parts = fen.split()
        if not parts:
            raise ValueError("empty fen")
        if len(parts) > 6:
            raise ValueError("expected fen to have at most 6 fields")
        bitboards, occupied_co = self._parse_board_fen(parts[0])
        turn_part = parts[1] if len(parts) > 1 else "w"
        if turn_part == "w":
            turn = WHITE
        elif turn_part == "b":
            turn = BLACK
        else:
            raise ValueError(f"expected 'w' or 'b' for turn, got {turn_part!r}")
        castling_rights = self._parse_castling(parts[2] if len(parts) > 2 else "-")
        ep_square = self._parse_en_passant(parts[3] if len(parts) > 3 else "-")
        halfmove_part = parts[4] if len(parts) > 4 else "0"
        if (
            halfmove_part.startswith("-")
            and halfmove_part[1:].isascii()
            and halfmove_part[1:].isdigit()
        ):
            raise ValueError("expected a non-negative halfmove clock")
        if not (halfmove_part.isascii() and halfmove_part.isdigit()):
            raise ValueError(f"expected a halfmove clock, got {halfmove_part!r}")
        halfmove_clock = int(halfmove_part)
        fullmove_part = parts[5] if len(parts) > 5 else "1"
        if (
            fullmove_part.startswith("-")
            and fullmove_part[1:].isascii()
            and fullmove_part[1:].isdigit()
        ):
            raise ValueError("expected a positive fullmove number")
        if not (fullmove_part.isascii() and fullmove_part.isdigit()):
            raise ValueError(f"expected a fullmove number, got {fullmove_part!r}")
        fullmove_number = int(fullmove_part)
        if fullmove_number < 1:
            raise ValueError("expected a positive fullmove number")

        self.pawns = bitboards[PAWN]
        self.knights = bitboards[KNIGHT]
        self.bishops = bitboards[BISHOP]
        self.rooks = bitboards[ROOK]
        self.queens = bitboards[QUEEN]
        self.kings = bitboards[KING]
        self._piece_bbs = (
            None,
            self.pawns,
            self.knights,
            self.bishops,
            self.rooks,
            self.queens,
            self.kings,
        )
        self.occupied_co = occupied_co
        self.turn = turn
        self.castling_rights = castling_rights
        self.ep_square = ep_square
        self.halfmove_clock = halfmove_clock
        self.fullmove_number = fullmove_number
        self.move_stack = []
        self._undo_stack = []
        self._key_stack = [self._transposition_key()]

    # -- attacks -----------------------------------------------------------

    def attacks_mask(self, square: int) -> int:
        bb_square = BB_SQUARES[square]
        if bb_square & self.pawns[WHITE]:
            return PAWN_ATTACKS[WHITE][square]
        if bb_square & self.pawns[BLACK]:
            return PAWN_ATTACKS[BLACK][square]
        if bb_square & (self.knights[WHITE] | self.knights[BLACK]):
            return KNIGHT_ATTACKS[square]
        if bb_square & (self.kings[WHITE] | self.kings[BLACK]):
            return KING_ATTACKS[square]
        occupied = self.occupied_co[WHITE] | self.occupied_co[BLACK]
        if bb_square & (self.bishops[WHITE] | self.bishops[BLACK]):
            return bishop_attacks(square, occupied)
        if bb_square & (self.rooks[WHITE] | self.rooks[BLACK]):
            return rook_attacks(square, occupied)
        if bb_square & (self.queens[WHITE] | self.queens[BLACK]):
            return bishop_attacks(square, occupied) | rook_attacks(square, occupied)
        return 0

    def attacks(self, square: int) -> list:
        return list(iter_bits(self.attacks_mask(square)))

    def is_attacked_by(self, color: bool, square: int) -> bool:
        if PAWN_ATTACKS[not color][square] & self.pawns[color]:
            return True
        if KNIGHT_ATTACKS[square] & self.knights[color]:
            return True
        if KING_ATTACKS[square] & self.kings[color]:
            return True
        occupied = self.occupied_co[WHITE] | self.occupied_co[BLACK]
        diag = self.bishops[color] | self.queens[color]
        if diag and (bishop_attacks(square, occupied) & diag):
            return True
        ortho = self.rooks[color] | self.queens[color]
        if ortho and (rook_attacks(square, occupied) & ortho):
            return True
        return False

    def is_check(self) -> bool:
        king_square = self.king(self.turn)
        if king_square is None:
            return False
        return self.is_attacked_by(not self.turn, king_square)

    def _has_valid_ep_target(self) -> bool:
        if self.ep_square is None:
            return False
        expected_rank = BB_RANK_6 if self.turn == WHITE else BB_RANK_3
        if not (BB_SQUARES[self.ep_square] & expected_rank):
            return False
        if self.occupied & BB_SQUARES[self.ep_square]:
            return False
        return bool(self.pawns[not self.turn] & BB_SQUARES[self.ep_square ^ 8])

    def is_valid(self) -> bool:
        if (self.kings[WHITE] & self.occupied_co[WHITE]).bit_count() != 1:
            return False
        if (self.kings[BLACK] & self.occupied_co[BLACK]).bit_count() != 1:
            return False
        if (self.kings[WHITE] | self.kings[BLACK]) & ~self.occupied:
            return False
        if self.pawns[WHITE] & (BB_RANK_1 | BB_RANK_8):
            return False
        if self.pawns[BLACK] & (BB_RANK_1 | BB_RANK_8):
            return False
        if self.is_attacked_by(self.turn, self.king(not self.turn)):
            return False
        if self.ep_square is not None:
            if not self._has_valid_ep_target():
                return False
            behind_square = self.ep_square + (8 if self.turn == WHITE else -8)
            if self.occupied & BB_SQUARES[behind_square]:
                return False
        for rights, color, king_square, rook_square in (
            (WHITE_OO, WHITE, _E1, _H1),
            (WHITE_OOO, WHITE, _E1, _A1),
            (BLACK_OO, BLACK, _E8, _H8),
            (BLACK_OOO, BLACK, _E8, _A8),
        ):
            if self.castling_rights & rights:
                if not self.kings[color] & BB_SQUARES[king_square]:
                    return False
                if not self.rooks[color] & BB_SQUARES[rook_square]:
                    return False
        return True

    # -- move generation ---------------------------------------------------

    def _generate_pawn_moves(self, turn, enemy, occupied):
        promotion_rank = BB_RANK_8 if turn == WHITE else BB_RANK_1
        start_rank = BB_RANK_2 if turn == WHITE else BB_RANK_7
        forward = 8 if turn == WHITE else -8
        pawns = self.pawns[turn]
        valid_ep = self.ep_square if self._has_valid_ep_target() else None
        ep_bb = BB_SQUARES[valid_ep] if valid_ep is not None else 0
        while pawns:
            from_square = bit_scan(pawns)
            pawns &= pawns - 1
            to_square = from_square + forward
            if 0 <= to_square < 64 and not occupied & BB_SQUARES[to_square]:
                if BB_SQUARES[to_square] & promotion_rank:
                    for promo in (QUEEN, ROOK, BISHOP, KNIGHT):
                        yield Move(from_square, to_square, promo)
                else:
                    yield Move(from_square, to_square)
                    if BB_SQUARES[from_square] & start_rank:
                        double_square = from_square + 2 * forward
                        if not occupied & BB_SQUARES[double_square]:
                            yield Move(from_square, double_square)
            for target in iter_bits(PAWN_ATTACKS[turn][from_square] & enemy):
                if BB_SQUARES[target] & promotion_rank:
                    for promo in (QUEEN, ROOK, BISHOP, KNIGHT):
                        yield Move(from_square, target, promo)
                else:
                    yield Move(from_square, target)
            if valid_ep is not None and (PAWN_ATTACKS[turn][from_square] & ep_bb):
                yield Move(from_square, valid_ep)

    def _generate_castling_moves(self, turn, occupied):
        opponent = not turn
        specs = (
            (
                (WHITE_OO, _E1, _H1, _G1, BB_SQUARES[_F1] | BB_SQUARES[_G1], (_E1, _F1, _G1)),
                (
                    WHITE_OOO,
                    _E1,
                    _A1,
                    _C1,
                    BB_SQUARES[_D1] | BB_SQUARES[_C1] | BB_SQUARES[_B1],
                    (_E1, _D1, _C1),
                ),
            )
            if turn == WHITE
            else (
                (BLACK_OO, _E8, _H8, _G8, BB_SQUARES[_F8] | BB_SQUARES[_G8], (_E8, _F8, _G8)),
                (
                    BLACK_OOO,
                    _E8,
                    _A8,
                    _C8,
                    BB_SQUARES[_D8] | BB_SQUARES[_C8] | BB_SQUARES[_B8],
                    (_E8, _D8, _C8),
                ),
            )
        )
        for right, king_sq, rook_sq, dest_sq, empty_mask, safe_squares in specs:
            if (
                self.castling_rights & right
                and self.kings[turn] & BB_SQUARES[king_sq]
                and self.rooks[turn] & BB_SQUARES[rook_sq]
                and not (occupied & empty_mask)
                and not any(self.is_attacked_by(opponent, sq) for sq in safe_squares)
            ):
                yield Move(king_sq, dest_sq)

    def generate_pseudo_legal_moves(self):
        turn = self.turn
        own = self.occupied_co[turn]
        enemy = self.occupied_co[not turn]
        occupied = self.occupied

        yield from self._generate_pawn_moves(turn, enemy, occupied)
        yield from self._generate_castling_moves(turn, occupied)

        for pieces, table in (
            (self.knights[turn], KNIGHT_ATTACKS),
            (self.kings[turn], KING_ATTACKS),
        ):
            while pieces:
                from_square = bit_scan(pieces)
                pieces &= pieces - 1
                for to_square in iter_bits(table[from_square] & ~own):
                    yield Move(from_square, to_square)

        for pieces, attack_fn in (
            (self.bishops[turn] | self.queens[turn], bishop_attacks),
            (self.rooks[turn] | self.queens[turn], rook_attacks),
        ):
            while pieces:
                from_square = bit_scan(pieces)
                pieces &= pieces - 1
                for to_square in iter_bits(attack_fn(from_square, occupied) & ~own):
                    yield Move(from_square, to_square)

    def generate_legal_moves(self):
        us = self.turn
        them = not us
        for move in self.generate_pseudo_legal_moves():
            undo = self._apply(move)
            king_square = self.king(us)
            legal = king_square is None or not self.is_attacked_by(them, king_square)
            self._undo(move, undo)
            if legal:
                yield move

    @property
    def legal_moves(self) -> list:
        return list(self.generate_legal_moves())

    # -- apply and undo ----------------------------------------------------

    def _apply(self, move: Move):
        us = self.turn
        them = not us
        from_square = move.from_square
        to_square = move.to_square
        piece_type = self._piece_type_at(from_square)
        if piece_type is None or not (self.occupied_co[us] & BB_SQUARES[from_square]):
            raise ValueError(
                f"no {'white' if us == WHITE else 'black'} piece at {square_name(from_square)}"
            )
        if self.occupied_co[us] & BB_SQUARES[to_square]:
            raise ValueError(f"cannot capture own piece at {square_name(to_square)}")
        captured_type = self._piece_type_at(to_square)
        captured_square = to_square
        if (
            piece_type == PAWN
            and self._has_valid_ep_target()
            and to_square == self.ep_square
            and captured_type is None
            and square_file(to_square) != square_file(from_square)
        ):
            captured_square = to_square ^ 8
            captured_type = PAWN
        castled_rook = False
        if piece_type == KING and abs(to_square - from_square) == 2:
            rook_from = from_square + 3 if to_square > from_square else from_square - 4
            castled_rook = bool(self.rooks[us] & BB_SQUARES[rook_from])
        undo = (
            captured_type,
            captured_square,
            castled_rook,
            self.castling_rights,
            self.ep_square,
            self.halfmove_clock,
            self.fullmove_number,
        )
        if captured_type is not None:
            self._remove_piece(captured_square, them, captured_type)
        self._remove_piece(from_square, us, piece_type)
        self._add_piece(to_square, us, move.promotion if move.promotion else piece_type)
        if castled_rook:
            if to_square > from_square:
                rook_from, rook_to = from_square + 3, from_square + 1
            else:
                rook_from, rook_to = from_square - 4, from_square - 1
            self._remove_piece(rook_from, us, ROOK)
            self._add_piece(rook_to, us, ROOK)
        self.castling_rights &= _CASTLING_MASKS[from_square] & _CASTLING_MASKS[to_square]
        if piece_type == KING:
            self.castling_rights &= (
                ~(WHITE_OO | WHITE_OOO) if us == WHITE else ~(BLACK_OO | BLACK_OOO)
            )
        self.ep_square = None
        if piece_type == PAWN and abs(to_square - from_square) == 16:
            self.ep_square = (from_square + to_square) // 2
        if piece_type == PAWN or captured_type is not None:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1
        if us == BLACK:
            self.fullmove_number += 1
        self.turn = them
        return undo

    def _undo(self, move: Move, undo) -> None:
        (
            captured_type,
            captured_square,
            castled_rook,
            castling_rights,
            ep_square,
            halfmove_clock,
            fullmove_number,
        ) = undo
        us = not self.turn
        self.turn = us
        self.castling_rights = castling_rights
        self.ep_square = ep_square
        self.halfmove_clock = halfmove_clock
        self.fullmove_number = fullmove_number
        from_square = move.from_square
        to_square = move.to_square
        placed_type = move.promotion if move.promotion else self._piece_type_at(to_square)
        if placed_type is None:
            raise ValueError(f"no piece to restore at {square_name(to_square)}")
        self._remove_piece(to_square, us, placed_type)
        self._add_piece(from_square, us, PAWN if move.promotion else placed_type)
        if castled_rook:
            if to_square > from_square:
                rook_from, rook_to = from_square + 3, from_square + 1
            else:
                rook_from, rook_to = from_square - 4, from_square - 1
            self._remove_piece(rook_to, us, ROOK)
            self._add_piece(rook_from, us, ROOK)
        if captured_type is not None:
            self._add_piece(captured_square, not us, captured_type)

    def push(self, move: Move) -> None:
        if move is None:
            raise ValueError("push() requires a move")
        undo = self._apply(move)
        self._undo_stack.append(undo)
        self.move_stack.append(move)
        self._key_stack.append(self._transposition_key())

    def pop(self) -> Move:
        if not self.move_stack:
            raise IndexError("pop() called on an empty move stack")
        move = self.move_stack.pop()
        undo = self._undo_stack.pop()
        self._key_stack.pop()
        self._undo(move, undo)
        return move

    def copy(self, stack: bool = True) -> "Board":
        board = Board.__new__(Board)
        board.pawns = list(self.pawns)
        board.knights = list(self.knights)
        board.bishops = list(self.bishops)
        board.rooks = list(self.rooks)
        board.queens = list(self.queens)
        board.kings = list(self.kings)
        board._piece_bbs = (
            None,
            board.pawns,
            board.knights,
            board.bishops,
            board.rooks,
            board.queens,
            board.kings,
        )
        board.occupied_co = list(self.occupied_co)
        board.turn = self.turn
        board.castling_rights = self.castling_rights
        board.ep_square = self.ep_square
        board.halfmove_clock = self.halfmove_clock
        board.fullmove_number = self.fullmove_number
        if stack:
            board.move_stack = list(self.move_stack)
            board._undo_stack = list(self._undo_stack)
            board._key_stack = list(self._key_stack)
        else:
            board.move_stack = []
            board._undo_stack = []
            board._key_stack = [board._transposition_key()]
        return board

    # -- move properties ---------------------------------------------------

    def is_legal(self, move: Move) -> bool:
        if not isinstance(move, Move):
            return False
        return any(candidate == move for candidate in self.generate_legal_moves())

    def is_capture(self, move: Move) -> bool:
        if not isinstance(move, Move):
            return False
        if not (self.occupied_co[self.turn] & BB_SQUARES[move.from_square]):
            return False
        if self.occupied_co[not self.turn] & BB_SQUARES[move.to_square]:
            return True
        return (
            self._has_valid_ep_target()
            and move.to_square == self.ep_square
            and bool(self.pawns[self.turn] & BB_SQUARES[move.from_square])
            and square_file(move.to_square) != square_file(move.from_square)
        )

    def gives_check(self, move: Move) -> bool:
        undo = self._apply(move)
        checked = self.is_check()
        self._undo(move, undo)
        return checked

    def is_castling(self, move: Move) -> bool:
        if not isinstance(move, Move):
            return False
        if not (self.kings[self.turn] & BB_SQUARES[move.from_square]):
            return False
        return (
            square_rank(move.to_square) == square_rank(move.from_square)
            and abs(square_file(move.to_square) - square_file(move.from_square)) > 1
        )

    # -- repetition and termination ----------------------------------------

    def _transposition_key(self):
        ep_square = self.ep_square if self.has_legal_en_passant() else None
        return (
            self.pawns[WHITE],
            self.pawns[BLACK],
            self.knights[WHITE],
            self.knights[BLACK],
            self.bishops[WHITE],
            self.bishops[BLACK],
            self.rooks[WHITE],
            self.rooks[BLACK],
            self.queens[WHITE],
            self.queens[BLACK],
            self.kings[WHITE],
            self.kings[BLACK],
            self.turn,
            self.castling_rights,
            ep_square,
        )

    def has_legal_en_passant(self) -> bool:
        if not self._has_valid_ep_target():
            return False
        turn = self.turn
        candidates = PAWN_ATTACKS[not turn][self.ep_square] & self.pawns[turn]
        while candidates:
            from_square = bit_scan(candidates)
            candidates &= candidates - 1
            move = Move(from_square, self.ep_square)
            undo = self._apply(move)
            king_square = self.king(turn)
            legal = king_square is None or not self.is_attacked_by(not turn, king_square)
            self._undo(move, undo)
            if legal:
                return True
        return False

    def is_repetition(self, count: int = 3) -> bool:
        if count <= 1:
            return True
        if not self._key_stack:
            return False
        key = self._key_stack[-1]
        return self._key_stack.count(key) >= count

    def is_fivefold_repetition(self) -> bool:
        return self.is_repetition(5)

    def is_fifty_moves(self) -> bool:
        return self.halfmove_clock >= 100 and any(self.generate_legal_moves())

    def is_seventyfive_moves(self) -> bool:
        return self.halfmove_clock >= 150 and any(self.generate_legal_moves())

    def is_insufficient_material(self) -> bool:
        if (
            self.pawns[WHITE]
            or self.pawns[BLACK]
            or self.rooks[WHITE]
            or self.rooks[BLACK]
            or self.queens[WHITE]
            or self.queens[BLACK]
        ):
            return False
        knights = self.knights[WHITE] | self.knights[BLACK]
        bishops = self.bishops[WHITE] | self.bishops[BLACK]
        if not knights and not bishops:
            return True
        if not bishops and knights.bit_count() == 1:
            return True
        if not knights and (
            not (bishops & BB_DARK_SQUARES) or not (bishops & BB_LIGHT_SQUARES)
        ):
            return True
        return False

    def is_checkmate(self) -> bool:
        return self.is_check() and not any(self.generate_legal_moves())

    def is_stalemate(self) -> bool:
        return not self.is_check() and not any(self.generate_legal_moves())

    def is_game_over(self, claim_draw: bool = False) -> bool:
        if not any(self.generate_legal_moves()):
            return True
        if self.is_insufficient_material():
            return True
        if self.is_seventyfive_moves():
            return True
        if self.is_fivefold_repetition():
            return True
        if claim_draw:
            if self.is_fifty_moves():
                return True
            if self.is_repetition(3):
                return True
        return False

    def outcome(self, claim_draw: bool = False) -> Outcome | None:
        if self.is_checkmate():
            return Outcome(Termination.CHECKMATE, not self.turn)
        if self.is_stalemate():
            return Outcome(Termination.STALEMATE, None)
        if self.is_insufficient_material():
            return Outcome(Termination.INSUFFICIENT_MATERIAL, None)
        if self.is_seventyfive_moves():
            return Outcome(Termination.SEVENTYFIVE_MOVES, None)
        if self.is_fivefold_repetition():
            return Outcome(Termination.FIVEFOLD_REPETITION, None)
        if claim_draw:
            if self.is_fifty_moves():
                return Outcome(Termination.FIFTY_MOVES, None)
            if self.is_repetition(3):
                return Outcome(Termination.THREEFOLD_REPETITION, None)
        return None

    # -- san ---------------------------------------------------------------

    def san(self, move: Move) -> str:
        if not isinstance(move, Move):
            raise ValueError("san() requires a move")
        if self.is_castling(move):
            san = "O-O" if square_file(move.to_square) == 6 else "O-O-O"
        else:
            piece_type = self._piece_type_at(move.from_square)
            if piece_type is None:
                raise ValueError(f"no piece at {square_name(move.from_square)}")
            is_capture = self.is_capture(move)
            if piece_type == PAWN:
                san = square_name(move.from_square)[0] if is_capture else ""
            else:
                san = PIECE_SYMBOLS[piece_type]
                others = [
                    candidate
                    for candidate in self.generate_legal_moves()
                    if candidate != move
                    and candidate.to_square == move.to_square
                    and self._piece_type_at(candidate.from_square) == piece_type
                ]
                if others:
                    same_file = any(
                        square_file(candidate.from_square) == square_file(move.from_square)
                        for candidate in others
                    )
                    same_rank = any(
                        square_rank(candidate.from_square) == square_rank(move.from_square)
                        for candidate in others
                    )
                    if not same_file:
                        san += square_name(move.from_square)[0]
                    elif not same_rank:
                        san += square_name(move.from_square)[1]
                    else:
                        san += square_name(move.from_square)
            if is_capture:
                san += "x"
            san += square_name(move.to_square)
            if move.promotion:
                san += "=" + PIECE_SYMBOLS[move.promotion]
        undo = self._apply(move)
        try:
            if self.is_check():
                san += "#" if not any(self.generate_legal_moves()) else "+"
        finally:
            self._undo(move, undo)
        return san

    def parse_san(self, san: str) -> Move:
        if not isinstance(san, str):
            raise ValueError(f"expected a san string, got {san!r}")
        token = _SAN_TRAILING_RE.sub("", san.strip())
        if not token:
            raise ValueError(f"invalid san: {san!r}")

        upper = token.upper()
        if upper in ("O-O", "0-0", "O-O-O", "0-0-0"):
            target_file = 6 if len(upper) == 3 else 2
            for move in self.generate_legal_moves():
                if self.is_castling(move) and square_file(move.to_square) == target_file:
                    return move
            raise ValueError(f"invalid san: {san!r}")

        match = _SAN_MOVE_RE.match(token)
        if match is None:
            raise ValueError(f"invalid san: {san!r}")

        piece_char = match.group("piece")
        from_file_char = match.group("from_file")
        from_rank_char = match.group("from_rank")
        sep = match.group("sep")
        to_square = parse_square(match.group("to"))
        promo_char = match.group("promo")

        piece_type = _SAN_PIECE_MAP[piece_char] if piece_char is not None else PAWN
        promotion = _SAN_PROMO_MAP[promo_char.lower()] if promo_char is not None else None
        if piece_type != PAWN and promotion is not None:
            raise ValueError(f"invalid san: {san!r}")

        from_file = ord(from_file_char) - ord("a") if from_file_char is not None else None
        from_rank = ord(from_rank_char) - ord("1") if from_rank_char is not None else None

        if piece_type == PAWN:
            if sep == "x" and from_file is None:
                raise ValueError(f"invalid san: {san!r}")
            if from_file is None and from_rank is not None:
                raise ValueError(f"invalid san: {san!r}")

        matches = []
        for move in self.generate_legal_moves():
            if move.to_square != to_square or move.promotion != promotion:
                continue
            if self._piece_type_at(move.from_square) != piece_type:
                continue
            if piece_type == KING and self.is_castling(move):
                continue
            if from_file is not None and square_file(move.from_square) != from_file:
                continue
            if from_rank is not None and square_rank(move.from_square) != from_rank:
                continue
            capture = self.is_capture(move)
            if sep == "x":
                if not capture:
                    continue
            elif sep == "-":
                if capture:
                    continue
            elif piece_type == PAWN:
                if from_file is None:
                    if capture:
                        continue
                elif from_rank is None:
                    if not capture:
                        continue
            elif capture:
                continue
            matches.append(move)

        if len(matches) != 1:
            raise ValueError(f"invalid san: {san!r}")
        return matches[0]

    # -- misc --------------------------------------------------------------

    def __str__(self) -> str:
        lines = []
        for rank_index in range(7, -1, -1):
            row = []
            for file_index in range(8):
                piece = self.piece_at(rank_index * 8 + file_index)
                row.append(piece.symbol() if piece else ".")
            lines.append(" ".join(row))
        lines.append("Turn: " + ("white" if self.turn == WHITE else "black"))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Board({self.fen()!r})"
