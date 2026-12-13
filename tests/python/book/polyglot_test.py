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

    def test_white_castling_and_en_passant_encoding(self) -> None:
        white_castle = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertEqual(
            polyglot.encode_move(white_castle, chess.Move.from_uci("e1g1")),
            chess.parse_square("h1") | (chess.parse_square("e1") << 6),
        )
        self.assertEqual(
            polyglot.encode_move(white_castle, chess.Move.from_uci("e1c1")),
            chess.parse_square("a1") | (chess.parse_square("e1") << 6),
        )

        ep_board = chess.Board("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2")
        self.assertEqual(
            polyglot.encode_move(ep_board, chess.Move.from_uci("d5e6")),
            chess.parse_square("e6") | (chess.parse_square("d5") << 6),
        )

    def test_published_polyglot_key_vectors_match_cpp_engine(self) -> None:
        board = chess.Board()
        self.assertEqual(polyglot.polyglot_key(board), 0x463B96181691FC9C)
        expected_sequence = (
            ("e2e4", 0x823C9B50FD114196),
            ("d7d5", 0x0756B94461C50FB0),
            ("e4e5", 0x662FAFB965DB29D4),
            ("f7f5", 0x22A48B5A8E47FF78),
            ("e1e2", 0x652A607CA3F242C1),
        )
        for uci_move, expected_key in expected_sequence:
            board.push(chess.Move.from_uci(uci_move))
            self.assertEqual(polyglot.polyglot_key(board), expected_key, uci_move)

        self.assertEqual(
            polyglot.polyglot_key(chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")),
            0xFDA239CC692A6053,
        )
        self.assertEqual(
            polyglot.polyglot_key(
                chess.Board("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2")
            ),
            0x849991DFA8617835,
        )
        self.assertEqual(
            polyglot.polyglot_key(
                chess.Board("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2")
            ),
            0x4BA8D401A2BC3ABC,
        )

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
        entries_by_key: dict[int, list[tuple[int, int]]] = {}
        for offset in range(0, len(data), 16):
            key, move, weight, _ = struct.unpack_from(">QHHI", data, offset)
            self.assertGreaterEqual(key, prev_key, "Polyglot book keys must be sorted ascending")
            prev_key = key
            entries_by_key.setdefault(key, []).append((move, weight))

        startpos_moves = entries_by_key.get(startpos_key, [])
        self.assertGreater(len(startpos_moves), 0, "Bundled book must contain startpos entries")
        self.assertTrue(all(weight > 0 for _, weight in startpos_moves))

        # Every entry at startpos and major 1-ply openings must match a legal move encoding.
        for opening_line in ([], ["e2e4"], ["d2d4"], ["g1f3"], ["c2c4"]):
            board = chess.Board()
            for uci in opening_line:
                board.push(chess.Move.from_uci(uci))
            legal_encoded = {polyglot.encode_move(board, m) for m in board.legal_moves}
            book_entries = entries_by_key.get(polyglot.polyglot_key(board), [])
            self.assertGreater(len(book_entries), 0, f"Bundled book must cover {opening_line}")
            for encoded_move, weight in book_entries:
                self.assertIn(
                    encoded_move,
                    legal_encoded,
                    f"Illegal Polyglot move {encoded_move:#x} in bundled book after {opening_line}",
                )
                self.assertGreater(weight, 0)

    def test_write_book_masks_field_widths_and_handles_empty_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_path = pathlib.Path(tmp) / "empty.bin"
            self.assertEqual(polyglot.write_book(empty_path, []), b"")
            self.assertEqual(empty_path.read_bytes(), b"")

            masked_path = pathlib.Path(tmp) / "masked.bin"
            payload = polyglot.write_book(
                masked_path,
                [(0x123456789ABCDEF0, 0x1FFFF, 0x10005, 0x100000007)],
            )
            self.assertEqual(
                struct.unpack(">QHHI", payload),
                (0x123456789ABCDEF0, 0xFFFF, 5, 7),
            )

            out_dir = pathlib.Path(tmp) / "as-dir"
            out_dir.mkdir()
            with self.assertRaises(IsADirectoryError):
                polyglot.write_book(out_dir, [])
            leftovers = [p.name for p in pathlib.Path(tmp).iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
