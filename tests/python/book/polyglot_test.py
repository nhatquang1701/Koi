"""Unit tests for tools/book/polyglot.py and the bundled CC0 opening book."""

from __future__ import annotations

import pathlib
import struct
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
for extra in (REPO_ROOT / "tools" / "book", REPO_ROOT / "tools" / "measurement"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import koi_chess as chess  # noqa: E402
import polyglot  # noqa: E402

BUNDLED_BOOK = REPO_ROOT / "assets" / "book" / "koi.bin"


class PolyglotTests(unittest.TestCase):
    def test_random_table_has_standard_781_entries(self) -> None:
        self.assertEqual(len(polyglot.POLYGLOT_RANDOM), 781)
        self.assertEqual(len(set(polyglot.POLYGLOT_RANDOM)), 781)

    def test_black_castling_and_all_four_promotion_encodings(self) -> None:
        black_castle = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
        self.assertEqual(
            polyglot.encode_move(black_castle, chess.Move.from_uci("e8g8")),
            chess.parse_square("h8") | (chess.parse_square("e8") << 6),
        )
        self.assertEqual(
            polyglot.encode_move(black_castle, chess.Move.from_uci("e8c8")),
            chess.parse_square("a8") | (chess.parse_square("e8") << 6),
        )

        promo_board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        a7 = chess.parse_square("a7")
        a8 = chess.parse_square("a8")
        for suffix, code in (("n", 1), ("b", 2), ("r", 3), ("q", 4)):
            encoded = polyglot.encode_move(promo_board, chess.Move.from_uci(f"a7a8{suffix}"))
            self.assertEqual(encoded, a8 | (a7 << 6) | (code << 12))

    def test_pinned_en_passant_does_not_hash_ep_file(self) -> None:
        # Capturing c6 exposes White's king on a5 to Black's rook on h5, so EP is illegal.
        pinned_ep = chess.Board("8/8/8/KPp4r/8/8/8/7k w - c6 0 1")
        no_ep = chess.Board("8/8/8/KPp4r/8/8/8/7k w - - 0 1")
        self.assertFalse(pinned_ep.has_legal_en_passant())
        self.assertEqual(polyglot.polyglot_key(pinned_ep), polyglot.polyglot_key(no_ep))

    def test_write_book_sorts_records_and_packs_big_endian_16_byte_entries(self) -> None:
        records = [
            (0x2000, 0x0123, 10, 1),
            (0x1000, 0x0345, 50, 2),
            (0x1000, 0x0234, 100, 3),
            (0x1000, 0x0111, 100, 4),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            book_path = pathlib.Path(tmp) / "nested" / "test.bin"
            payload = polyglot.write_book(book_path, records)
            self.assertEqual(len(payload), 4 * 16)
            self.assertEqual(book_path.read_bytes(), payload)

            unpacked = [
                struct.unpack(">QHHI", payload[offset : offset + 16])
                for offset in range(0, len(payload), 16)
            ]
            self.assertEqual(
                unpacked,
                [
                    (0x1000, 0x0111, 100, 4),
                    (0x1000, 0x0234, 100, 3),
                    (0x1000, 0x0345, 50, 2),
                    (0x2000, 0x0123, 10, 1),
                ],
            )

    def test_bundled_cc0_book_is_sorted_aligned_and_covers_startpos(self) -> None:
        self.assertTrue(BUNDLED_BOOK.is_file(), f"Missing bundled book: {BUNDLED_BOOK}")
        data = BUNDLED_BOOK.read_bytes()
        self.assertGreater(len(data), 0)
        self.assertEqual(len(data) % 16, 0)

        startpos_key = polyglot.polyglot_key(chess.Board())
        prev_key = 0
        startpos_moves = []
        for offset in range(0, len(data), 16):
            key, move, weight, _ = struct.unpack_from(">QHHI", data, offset)
            self.assertGreaterEqual(key, prev_key, "Polyglot book keys must be sorted ascending")
            prev_key = key
            if key == startpos_key:
                startpos_moves.append((move, weight))
        self.assertGreater(len(startpos_moves), 0, "Bundled book must contain startpos entries")
        self.assertTrue(all(weight > 0 for _, weight in startpos_moves))


if __name__ == "__main__":
    unittest.main()
