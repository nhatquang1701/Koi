"""Unit tests for tools/measurement/tune_eval.py parsing, features, and containers."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
sys.path.insert(0, str(REPO_ROOT / "tools" / "measurement"))

import tune_eval  # noqa: E402

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ENDGAME = "4k3/8/8/8/4P3/4P3/8/4K3 w - - 0 1"
BLACK_PAWNS = "4k3/p7/p7/1p6/8/8/8/4K3 b - - 0 1"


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
        with self.assertRaises(ValueError):
            tune_eval.parse_rows(f"{STARTPOS},1-0,extra-column")

    def test_nnue_v2_features_encode_kings_and_pawn_structure_flags(self) -> None:
        # Start position has 30 non-king pieces + 2 kings + 16 non-doubled/non-isolated/non-passed pawn files.
        start_features = tune_eval.nnue_v2_features(STARTPOS)
        self.assertEqual(len(start_features), 960)
        self.assertEqual(sum(start_features[:768]), 30)
        self.assertEqual(sum(start_features[768:896]), 2)
        self.assertEqual(sum(start_features[896:]), 16)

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

        # Black has doubled, connected, passed a-pawns (a7, a6) supported by b5 pawn.
        black_features = tune_eval.nnue_v2_features(BLACK_PAWNS)
        # Black file a (file 0): base = 896 + 32 + 0 = 928 -> present=1, doubled=1, isolated=0, passed=1.
        self.assertEqual(black_features[928:932], [1, 1, 0, 1])
        # Black file b (file 1): base = 932 -> present=1, doubled=0, isolated=0, passed=1.
        self.assertEqual(black_features[932:936], [1, 0, 0, 1])
        self.assertEqual(sum(black_features[896:928]), 0)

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

    def test_clamp_round_bottleneck_activations_and_output_shift_selection(self) -> None:
        self.assertEqual(tune_eval._clamp_round(-500.0, -128, 127), -128)
        self.assertEqual(tune_eval._clamp_round(500.0, -128, 127), 127)
        self.assertEqual(tune_eval._clamp_round(12.6, -128, 127), 13)

        # Single active feature (index 0) drives hidden[0]=64 -> bottleneck[0]=(64*2)>>1 + 3 = 67.
        sample = [[1] + [0] * 959]
        feature_weights = [0] * (960 * 256)
        feature_weights[0] = 64
        hidden_bias = [0] * 256
        bottleneck_weights = [0] * (256 * 32)
        bottleneck_weights[0] = 2
        bottleneck_bias = [3] + [0] * 31
        activations = tune_eval._compute_legacy_bottleneck_activations(
            sample,
            feature_weights,
            hidden_bias,
            bottleneck_weights,
            bottleneck_bias,
            bottleneck_shift=1,
        )
        self.assertEqual(len(activations), 1)
        self.assertEqual(activations[0][0], 67)
        self.assertEqual(activations[0][1:], [0] * 31)

        # Output shift grid search picks a valid shift in (3..7) with bounded MAE.
        mae, shift, out_w, out_b = tune_eval._select_legacy_output_shift(
            output=[0.5] + [0.0] * 31,
            output_bias=0.1,
            activations=activations,
            reference=[140.0],
            hidden_scale=128.0,
            score_scale=400.0,
        )
        self.assertIn(shift, (3, 4, 5, 6, 7))
        self.assertEqual(len(out_w), 32)
        self.assertTrue(all(-128 <= w <= 127 for w in out_w))
        self.assertIsInstance(out_b, int)
        self.assertLess(mae, 10.0)

    def test_nnue_main_synthetic_exports_with_explicit_splits_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            train = root / "train.csv"
            val = root / "val.csv"
            holdout = root / "holdout.csv"
            train.write_text(f"{STARTPOS},1-0\n{ENDGAME},1/2-1/2\n", encoding="utf-8")
            val.write_text(f"{ENDGAME},0-1\n", encoding="utf-8")
            holdout.write_text(f"{STARTPOS},draw\n", encoding="utf-8")

            net_a = root / "out" / "explicit.nnue"
            rc_a = tune_eval.main(
                [
                    "nnue",
                    "--train",
                    str(train),
                    "--validation",
                    str(val),
                    "--holdout",
                    str(holdout),
                    "--output-network",
                    str(net_a),
                    "--seed",
                    "11",
                    "--backend",
                    "auto",
                    "--device",
                    "auto",
                ]
            )
            self.assertEqual(rc_a, 0)
            meta_a_path = net_a.with_suffix(".nnue.json")
            self.assertTrue(net_a.is_file() and meta_a_path.is_file())
            meta_a = json.loads(meta_a_path.read_text(encoding="utf-8"))
            self.assertEqual(meta_a["schema"], "koi-nnue-training-metadata-v1")
            self.assertEqual(meta_a["format_version"], 2)
            self.assertEqual(meta_a["backend"], "synthetic")
            self.assertEqual(meta_a["device"], "cpu")
            self.assertEqual(meta_a["split_counts"], {"train": 2, "validation": 1, "holdout": 1})
            self.assertEqual(
                meta_a["network_sha256"],
                hashlib.sha256(net_a.read_bytes()).hexdigest(),
            )

            # Manifest with nested relative split paths produces identical network bytes.
            manifest = root / "splits.json"
            manifest.write_text(
                json.dumps(
                    {
                        "splits": {
                            "train": "train.csv",
                            "validation": "val.csv",
                            "holdout": "holdout.csv",
                        }
                    }
                ),
                encoding="utf-8",
            )
            net_b = root / "out" / "manifest.nnue"
            meta_b_path = root / "out" / "custom-meta.json"
            rc_b = tune_eval.main(
                [
                    "nnue",
                    "--manifest",
                    str(manifest),
                    "--output-network",
                    str(net_b),
                    "--output-metadata",
                    str(meta_b_path),
                    "--seed",
                    "11",
                    "--backend",
                    "synthetic",
                ]
            )
            self.assertEqual(rc_b, 0)
            self.assertEqual(net_a.read_bytes(), net_b.read_bytes())
            meta_b = json.loads(meta_b_path.read_text(encoding="utf-8"))
            self.assertEqual(meta_a["split_hashes"], meta_b["split_hashes"])
            self.assertEqual(meta_a["payload_sha256"], meta_b["payload_sha256"])

    def test_main_and_nnue_main_reject_retired_subcommands_and_invalid_cli_combinations(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(tune_eval.main([]), 2)
            self.assertEqual(tune_eval.main(["classical"]), 2)
        self.assertIn("only the 'nnue' subcommand remains", err.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            corpus = root / "c.csv"
            corpus.write_text(f"{STARTPOS},1-0\n", encoding="utf-8")
            bad_manifest = root / "bad.json"
            bad_manifest.write_text('{"splits": {"train": "c.csv"}}', encoding="utf-8")
            corrupt_manifest = root / "corrupt.json"
            corrupt_manifest.write_text("{not-json", encoding="utf-8")
            out_net = root / "rejected.nnue"

            cases = [
                # Incomplete splits.
                ["--train", str(corpus), "--output-network", str(out_net)],
                # Combining --manifest and explicit split.
                ["--manifest", str(bad_manifest), "--train", str(corpus), "--output-network", str(out_net)],
                # Manifest missing validation/holdout.
                ["--manifest", str(bad_manifest), "--output-network", str(out_net)],
                # Corrupt JSON manifest.
                ["--manifest", str(corrupt_manifest), "--output-network", str(out_net)],
                # Missing corpus file.
                [
                    "--train",
                    str(root / "missing.csv"),
                    "--validation",
                    str(corpus),
                    "--holdout",
                    str(corpus),
                    "--output-network",
                    str(out_net),
                ],
            ]
            for argv in cases:
                with contextlib.redirect_stderr(io.StringIO()) as stderr_buf:
                    rc = tune_eval.nnue_main(argv)
                self.assertEqual(rc, 2, argv)
                self.assertIn("tune_eval.py nnue:", stderr_buf.getvalue())
            self.assertFalse(out_net.exists())

    def test_numpy_vectorized_helpers_match_pure_python_fallback(self) -> None:
        if tune_eval.np is None:
            self.skipTest("NumPy is not installed")
        sample = [
            tune_eval.nnue_v2_features(STARTPOS),
            tune_eval.nnue_v2_features(ENDGAME),
        ]
        fw = [((i * 17) % 11) - 5 for i in range(960 * 256)]
        hb = [((i * 13) % 9) - 4 for i in range(256)]
        bw = [((i * 7) % 7) - 3 for i in range(256 * 32)]
        bb = [((i * 5) % 9) - 4 for i in range(32)]
        out_f = [((i * 3) % 11 - 5) * 0.05 for i in range(32)]
        ref = [35.0, -20.0]

        np_act = tune_eval._compute_legacy_bottleneck_activations(sample, fw, hb, bw, bb, 5)
        np_shift = tune_eval._select_legacy_output_shift(out_f, 0.05, np_act, ref, 128.0, 400.0)
        np_packed = (
            tune_eval._pack_int16(fw[:64]),
            tune_eval._pack_int32(hb[:64]),
            tune_eval._pack_int8(bw[:64]),
        )

        saved_np = tune_eval.np
        try:
            tune_eval.np = None
            py_act = tune_eval._compute_legacy_bottleneck_activations(sample, fw, hb, bw, bb, 5)
            py_shift = tune_eval._select_legacy_output_shift(out_f, 0.05, py_act, ref, 128.0, 400.0)
            py_packed = (
                tune_eval._pack_int16(fw[:64]),
                tune_eval._pack_int32(hb[:64]),
                tune_eval._pack_int8(bw[:64]),
            )
        finally:
            tune_eval.np = saved_np

        self.assertEqual(np_act, py_act)
        self.assertEqual(np_shift[1:], py_shift[1:])
        self.assertAlmostEqual(np_shift[0], py_shift[0], places=9)
        self.assertEqual(np_packed, py_packed)

    def test_nnue_main_mps_device_option_handled_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            corpus = root / "c.csv"
            corpus.write_text(f"{STARTPOS},1-0\n", encoding="utf-8")
            out_net = root / "mps.nnue"
            with contextlib.redirect_stderr(io.StringIO()) as stderr_buf:
                rc = tune_eval.nnue_main(
                    [
                        "--train", str(corpus),
                        "--validation", str(corpus),
                        "--holdout", str(corpus),
                        "--output-network", str(out_net),
                        "--backend", "synthetic",
                        "--device", "mps",
                    ]
                )
            self.assertEqual(rc, 0, stderr_buf.getvalue())
            self.assertTrue(out_net.is_file())

            # Output directory and aliasing guards protect inputs and avoid colliding outputs.
            subdir = root / "subdir"
            subdir.mkdir()
            corpus_before = corpus.read_text(encoding="utf-8")
            for bad_args, expected_err in (
                (
                    ["--train", str(corpus), "--validation", str(corpus), "--holdout", str(corpus),
                     "--output-network", str(subdir)],
                    "existing directory",
                ),
                (
                    ["--train", str(corpus), "--validation", str(corpus), "--holdout", str(corpus),
                     "--output-network", str(root / "same.nnue"), "--output-metadata", str(root / "same.nnue")],
                    "distinct files",
                ),
                (
                    ["--train", str(corpus), "--validation", str(corpus), "--holdout", str(corpus),
                     "--output-network", str(corpus)],
                    "must not overwrite",
                ),
                (
                    ["--train", str(corpus), "--validation", str(corpus), "--holdout", str(corpus),
                     "--output-network", str(root / "ok.nnue"), "--output-metadata", str(corpus)],
                    "must not overwrite",
                ),
            ):
                with self.subTest(expected_err=expected_err):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        rc_bad = tune_eval.nnue_main(bad_args)
                    self.assertEqual(rc_bad, 2)
                    self.assertIn(expected_err, err.getvalue())
            self.assertEqual(corpus.read_text(encoding="utf-8"), corpus_before)


if __name__ == "__main__":
    unittest.main()
