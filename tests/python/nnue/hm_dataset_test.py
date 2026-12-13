"""Unit tests for tools/measurement/hm_dataset.py (HalfKA-HM v9..v14 encoder & mmap datasets)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import pathlib
import sys
import tempfile
import unittest

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]
    NUMPY_AVAILABLE = False

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(REPO_ROOT / "tools" / "measurement"))

if NUMPY_AVAILABLE:
    import hm_dataset  # noqa: E402
else:
    hm_dataset = None  # type: ignore[assignment]

SAMPLE_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",
    "2kr3r/ppp2ppp/2npbn2/4p3/4P3/2NPBN2/PPP2PPP/R3K2R w KQ - 4 9",
    "8/5pk1/6p1/3P4/8/2K5/8/8 w - - 0 42",
    "1K6/P7/8/8/8/8/7p/6k1 b - - 0 60",
]


def _reference_hm_encode(fen: str, *, hm32: bool) -> tuple[list[int], list[int], int]:
    """Direct transcription of src/koi/evaluation_features.hpp for differential checks."""
    board_str, turn = fen.split()[:2]
    stm_white = turn == "w"
    pieces = []
    w_king = b_king = -1
    pt_map = {"p": 1, "n": 2, "b": 3, "r": 4, "q": 5, "k": 6}
    for r_idx, rank_str in enumerate(board_str.split("/")):
        rank = 7 - r_idx
        file_idx = 0
        for ch in rank_str:
            if ch.isdigit():
                file_idx += int(ch)
            else:
                sq = rank * 8 + file_idx
                is_white = ch.isupper()
                pt = pt_map[ch.lower()]
                pieces.append((sq, pt, is_white))
                if pt == 6:
                    if is_white:
                        w_king = sq
                    else:
                        b_king = sq
                file_idx += 1

    def encode_persp(persp_white: bool) -> list[int]:
        ksq = w_king if persp_white else b_king
        ksq_v = ksq if persp_white else (ksq ^ 56)
        file_idx = ksq_v & 7
        rank_idx = ksq_v >> 3
        mirror_h = 7 if file_idx >= 4 else 0
        file_0_3 = (file_idx ^ 7) if file_idx >= 4 else file_idx
        slot32 = rank_idx * 4 + file_0_3
        bucket = slot32 if hm32 else hm_dataset.KING_BUCKET_10_TABLE[slot32]
        sq_xor = (0 if persp_white else 56) ^ mirror_h
        out = []
        for sq, pt, is_white in pieces:
            plane = (pt - 1) if (is_white == persp_white) else (pt + 5)
            out.append(bucket * 768 + plane * 64 + (sq ^ sq_xor))
        out.sort()
        return out

    w_idx = encode_persp(True)
    b_idx = encode_persp(False)
    out_bucket = min(7, (32 - min(32, len(pieces))) // 4)
    return (w_idx, b_idx, out_bucket) if stm_white else (b_idx, w_idx, out_bucket)


@unittest.skipUnless(NUMPY_AVAILABLE, "numpy is not installed")
class HmEncoderTests(unittest.TestCase):
    def test_hm10_and_hm32_match_cpp_reference_formula(self) -> None:
        for fen in SAMPLE_FENS:
            for feature_set, hm32 in (
                (hm_dataset.HM10_FEATURE_SET, False),
                (hm_dataset.HM32_FEATURE_SET, True),
            ):
                with self.subTest(fen=fen, feature_set=feature_set):
                    actual = hm_dataset.encode_fen_hm(fen, feature_set=feature_set)
                    expected = _reference_hm_encode(fen, hm32=hm32)
                    self.assertEqual(actual, expected)

    def test_horizontal_mirror_invariance(self) -> None:
        # Mirroring the entire board horizontally must produce the exact same
        # HalfKA-HM feature indices for both perspectives (for both HM10 and HM32).
        for fen in SAMPLE_FENS:
            for feature_set in (hm_dataset.HM10_FEATURE_SET, hm_dataset.HM32_FEATURE_SET):
                orig = hm_dataset.encode_fen_hm(fen, feature_set=feature_set, mirror_h=False)
                mirrored = hm_dataset.encode_fen_hm(fen, feature_set=feature_set, mirror_h=True)
                self.assertEqual(orig, mirrored, f"{feature_set}: {fen}")

    def test_all_64_king_squares_map_to_valid_buckets(self) -> None:
        seen_hm10 = set()
        seen_hm32 = set()
        for ksq in range(64):
            w_base10, _ = hm_dataset._HM10_WHITE_KING_TBL[ksq]
            b_base10, _ = hm_dataset._HM10_BLACK_KING_TBL[ksq ^ 56]
            self.assertEqual(w_base10, b_base10)
            seen_hm10.add(w_base10 // 768)

            w_base32, _ = hm_dataset._HM32_WHITE_KING_TBL[ksq]
            b_base32, _ = hm_dataset._HM32_BLACK_KING_TBL[ksq ^ 56]
            self.assertEqual(w_base32, b_base32)
            seen_hm32.add(w_base32 // 768)
        self.assertEqual(seen_hm10, set(range(10)))
        self.assertEqual(seen_hm32, set(range(32)))

    def test_parse_corpus_line_supports_koi_and_bullet_pov(self) -> None:
        w_fen = SAMPLE_FENS[0]
        b_fen = SAMPLE_FENS[1]
        # Koi format: already STM POV.
        self.assertEqual(hm_dataset.parse_corpus_line(f"{b_fen};-35;e7e5;0.5"), (b_fen, -35, 0.5))
        parsed_no_res = hm_dataset.parse_corpus_line(f"{w_fen};20;e2e4")
        self.assertIsNotNone(parsed_no_res)
        self.assertEqual(parsed_no_res[:2], (w_fen, 20))
        self.assertTrue(math.isnan(parsed_no_res[2]))
        # Bullet pipe format: white POV converted to STM POV when black to move.
        self.assertEqual(hm_dataset.parse_corpus_line(f"{w_fen} | 42 | 1.0"), (w_fen, 42, 1.0))
        self.assertEqual(hm_dataset.parse_corpus_line(f"{b_fen} | 42 | 1.0"), (b_fen, -42, 0.0))
        self.assertEqual(hm_dataset.parse_corpus_line(f"{b_fen} | -18 | 0.5"), (b_fen, 18, 0.5))
        # Rejects out-of-range cp and malformed lines.
        self.assertIsNone(hm_dataset.parse_corpus_line(f"{w_fen};9999;e2e4"))
        self.assertIsNone(hm_dataset.parse_corpus_line("# comment"))
        self.assertIsNone(hm_dataset.parse_corpus_line("not a valid line"))


@unittest.skipUnless(NUMPY_AVAILABLE, "numpy is not installed")
class HmMmapDatasetTests(unittest.TestCase):
    def test_build_and_read_mmap_round_trip_hm10_and_hm32(self) -> None:
        lines = [
            f"{SAMPLE_FENS[0]} | 25 | 1.0",
            f"{SAMPLE_FENS[1]} | 30 | 0.5",
            f"{SAMPLE_FENS[2]} | -120 | 0.0",
            f"{SAMPLE_FENS[4]} | 240 | 1.0",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            corpus = root / "bullet.txt"
            corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
            for feature_set, expected_inputs in (
                (hm_dataset.HM10_FEATURE_SET, 7680),
                (hm_dataset.HM32_FEATURE_SET, 24576),
            ):
                out_dir = root / f"ds_{feature_set}"
                rc = hm_dataset.main(
                    [
                        "--input", str(corpus),
                        "--out-dir", str(out_dir),
                        "--feature-set", feature_set,
                        "--mirror-h",
                    ]
                )
                self.assertEqual(rc, 0)
                with hm_dataset.MmapHmDataset(out_dir) as ds:
                    self.assertEqual(ds.rows, 8)
                    self.assertEqual(ds.input_units, expected_inputs)
                    self.assertEqual(ds.pad_idx, expected_inputs)
                    self.assertTrue(ds.has_results)
                    own, opp, buckets, scores, results = ds.read_block(np.arange(ds.rows))
                    self.assertEqual(own.dtype, np.int32)
                    self.assertEqual(own.shape, (8, 32))
                    # Original row 0 and mirrored row 1 are identical.
                    self.assertTrue(np.array_equal(own[0], own[1]))
                    self.assertTrue(np.array_equal(opp[0], opp[1]))
                    # Row 2 (black to move, white cp=+30, res=0.5) -> stm cp=-30, res=0.5.
                    self.assertEqual(int(scores[2]), -30)
                    self.assertAlmostEqual(float(results[2]), 0.5)
                    # Row 4 (black to move, white cp=-120, res=0.0) -> stm cp=+120, res=1.0.
                    self.assertEqual(int(scores[4]), 120)
                    self.assertAlmostEqual(float(results[4]), 1.0)
                    # Row 6 (5 pieces -> bucket 6).
                    self.assertEqual(int(buckets[6]), 6)

    def test_legacy_int32_negative_pad_mmap_normalizes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            own = np.full((3, 32), -1, dtype="<i4")
            opp = np.full((3, 32), -1, dtype="<i4")
            own[0, :2] = [10, 20]
            opp[0, :2] = [30, 40]
            (root / "own.bin").write_bytes(own.tobytes())
            (root / "opp.bin").write_bytes(opp.tobytes())
            (root / "buckets.bin").write_bytes(np.asarray([0, 3, 7], dtype=np.uint8).tobytes())
            (root / "scores.bin").write_bytes(np.asarray([15, -5, 80], dtype="<i2").tobytes())
            (root / "meta.json").write_text(
                json.dumps({"rows": 3, "feature_set": "halfka-hm-v2", "pad_idx": -1}),
                encoding="utf-8",
            )
            with hm_dataset.MmapHmDataset(root) as ds:
                o, p, b, s, r = ds.read_block(np.asarray([0, 2]))
                self.assertEqual(int(o[0, 0]), 10)
                self.assertEqual(int(o[0, 2]), 7680)
                self.assertEqual(int(p[0, 2]), 7680)
                self.assertEqual(list(b), [0, 7])
                self.assertEqual(list(s), [15.0, 80.0])
                self.assertIsNone(r)

    def test_cli_rejects_missing_input_and_invalid_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc = hm_dataset.main(
                    ["--input", str(root / "missing.txt"), "--out-dir", str(root / "out")]
                )
            self.assertEqual(rc, 2)
            self.assertIn("not found", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
