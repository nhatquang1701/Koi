"""Unit tests for tools/measurement/tune_eval.py parsing, features, and containers."""

from __future__ import annotations

import hashlib
import pathlib
import struct
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(REPO_ROOT / "tools" / "measurement"))

import tune_eval  # noqa: E402

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ENDGAME = "4k3/8/8/8/4P3/4P3/8/4K3 w - - 0 1"


class TuneEvalTests(unittest.TestCase):
    def test_parse_rows_normalizes_delimiters_headers_and_result_aliases(self) -> None:
        corpus = "\n".join(
            [
                "# comment ignored",
                "fen,result",
                f"{STARTPOS},win",
                f"{STARTPOS}\tloss",
                f"{STARTPOS} | draw",
                f"{ENDGAME} 1",
                f"{ENDGAME} -1",
                f"{ENDGAME} 0",
            ]
        )
        rows = tune_eval.parse_rows(corpus)
        self.assertEqual(
            rows,
            [
                (STARTPOS, "1-0"),
                (STARTPOS, "0-1"),
                (STARTPOS, "1/2-1/2"),
                (ENDGAME, "1-0"),
                (ENDGAME, "0-1"),
                (ENDGAME, "1/2-1/2"),
            ],
        )
        # Canonical text and SHA-256 are deterministic across input delimiters.
        canonical = tune_eval.canonical_corpus_text(rows)
        self.assertEqual(tune_eval.corpus_sha256(rows), hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    def test_parse_rows_rejects_empty_invalid_result_and_invalid_fen(self) -> None:
        with self.assertRaises(ValueError):
            tune_eval.parse_rows("# only comments\n\n")
        with self.assertRaises(ValueError):
            tune_eval.parse_rows(f"{STARTPOS},bogus")
        with self.assertRaises(ValueError):
            tune_eval.parse_rows("8/8/8/8/8/8/8/8 w - - 0 1,1-0")
        with self.assertRaises(ValueError):
            tune_eval.parse_rows("only-one-token")

    def test_nnue_v2_features_encode_kings_and_pawn_structure_flags(self) -> None:
        # White has doubled, isolated, passed e-pawns on e3 and e4; kings on e1 and e8.
        features = tune_eval.nnue_v2_features(ENDGAME)
        self.assertEqual(len(features), 960)
        # White king on e1 (square 4) -> 768 + 4; Black king on e8 (square 60) -> 768 + 64 + 60.
        self.assertEqual(features[768 + 4], 1)
        self.assertEqual(features[768 + 64 + 60], 1)
        # White pawns on file e (file 4): base = 896 + 0*32 + 4*4 = 912 -> present, doubled, isolated, passed.
        self.assertEqual(features[912:916], [1, 1, 1, 1])
        # Black has no pawns -> all black pawn-file flags are zero.
        self.assertEqual(sum(features[928:960]), 0)

    def test_v2_and_v3_containers_carry_magic_version_and_payload_sha256(self) -> None:
        payload = tune_eval.synthetic_nnue_payload(seed=7)
        self.assertEqual(payload, tune_eval.synthetic_nnue_payload(seed=7))
        self.assertNotEqual(payload, tune_eval.synthetic_nnue_payload(seed=8))

        v2_bytes, v2_sha = tune_eval.nnue_container(payload)
        self.assertEqual(v2_sha, hashlib.sha256(payload).hexdigest())
        magic, version, inp, hid, bot, out, q_len, f_len, p_len = struct.unpack_from("<8sI4IHHQ", v2_bytes, 0)
        self.assertEqual(magic, b"KOI-NNUE")
        self.assertEqual(version, 2)
        self.assertEqual((inp, hid, bot, out), tune_eval.NNUE_ARCHITECTURE)
        self.assertEqual(q_len, len(tune_eval.NNUE_QUANTIZATION))
        self.assertEqual(f_len, len(tune_eval.NNUE_FEATURE_SET))
        self.assertEqual(p_len, len(payload))
        self.assertTrue(v2_bytes.endswith(payload))

        v3_bytes, v3_sha = tune_eval.nnue_container_v3(payload, 5, 6, 4)
        self.assertEqual(v3_sha, v2_sha)
        magic3, version3, _, _, _, _, s0, s1, s2, pad = struct.unpack_from("<8sI4I4B", v3_bytes, 0)
        self.assertEqual(magic3, b"KOI-NNUE")
        self.assertEqual(version3, 3)
        self.assertEqual((s0, s1, s2, pad), (5, 6, 4, 0))
        self.assertTrue(v3_bytes.endswith(payload))


if __name__ == "__main__":
    unittest.main()
