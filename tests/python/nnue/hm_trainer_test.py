"""End-to-end tests for tools/measurement/train_nnue_hm.py (HalfKA-HM v9..v14).

Verifies:
* Forward & backward equivalence of the Apple Silicon M4 dense-GEMM + pre-folded
  factorizer model against a naive ``EmbeddingBag`` + ``torch.bmm`` reference.
* Exact 0-cp-diff parity between Python ``integer_scores_hm`` and the compiled
  C++ ``koi --nnue <net> eval <fen>`` engine across all six container versions
  (v9, v10, v11, v12 pairwise, v13 PSQT, v14 HM32) plus ``nnue_info.py`` checks.
* Exact 0-cp-diff cross-version warm-start (v9->v10, v10->v11, v11->v13, and
  v11->v14 HM10->HM32 expansion).
* Deterministic training, SWA top-K checkpoint averaging, float checkpoint reuse,
  async double-buffered mmap streaming, and fail-closed CLI validation.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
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

import nnue_info  # noqa: E402
if NUMPY_AVAILABLE:
    import hm_dataset  # noqa: E402
    import train_nnue_hm  # noqa: E402
else:
    hm_dataset = None  # type: ignore[assignment]
    train_nnue_hm = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as F

    TORCH_AVAILABLE = NUMPY_AVAILABLE
except Exception:  # pragma: no cover
    torch = None
    F = None
    TORCH_AVAILABLE = False

PARITY_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",
    "2kr3r/ppp2ppp/2npbn2/4p3/4P3/2NPBN2/PPP2PPP/R3K2R w KQ - 4 9",
    "8/5pk1/6p1/3P4/8/2K5/8/8 w - - 0 42",
    "1K6/P7/8/8/8/8/7p/6k1 b - - 0 60",
]

TOY_CORPUS_LINES = [
    f"{PARITY_FENS[0]} | 25 | 1.0",
    f"{PARITY_FENS[1]} | 15 | 0.5",
    f"{PARITY_FENS[2]} | -60 | 0.0",
    f"{PARITY_FENS[3]} | 90 | 1.0",
    f"{PARITY_FENS[4]} | 240 | 1.0",
    f"{PARITY_FENS[5]} | -180 | 0.0",
]


def _naive_reference_forward(
    model: "train_nnue_hm.KoiHalfkaHmNet",
    own_idx: "torch.Tensor",
    opp_idx: "torch.Tensor",
    buckets: "torch.Tensor",
) -> "torch.Tensor":
    """Slow reference implementation using per-sample weights + ``torch.bmm``."""
    pad = model.pad_idx

    def _bag(idx: "torch.Tensor", feat: "torch.Tensor", fact: "torch.Tensor") -> "torch.Tensor":
        mask = (idx != pad).to(torch.float32)
        safe = idx.clamp(max=pad - 1).to(torch.int64)
        base = F.embedding_bag(safe, feat, mode="sum", per_sample_weights=mask)
        f_idx = torch.remainder(safe, 768)
        f_out = F.embedding_bag(f_idx, fact, mode="sum", per_sample_weights=mask)
        return base + f_out

    own = torch.clamp(_bag(own_idx, model.feature, model.factorizer) + model.hidden_bias, 0.0, 1.0)
    opp = torch.clamp(_bag(opp_idx, model.feature, model.factorizer) + model.hidden_bias, 0.0, 1.0)
    if model.is_pairwise:
        half = model.hidden_units // 2
        x = torch.cat([own[:, :half] * own[:, half:], opp[:, :half] * opp[:, half:]], dim=1)
    else:
        x = torch.cat([own * own, opp * opp], dim=1)

    b64 = buckets.to(torch.int64)
    w_skip = (model.skip_base + model.skip_delta)[b64]
    out = (x * w_skip).sum(dim=1) + model.out_bias[b64]
    if model.has_l1:
        w_l1 = (model.l1_base + model.l1_delta)[b64]  # (B, L1, head_in)
        b_l1 = (model.l1_bias_base + model.l1_bias_delta)[b64]
        l1_pre = torch.bmm(w_l1, x.unsqueeze(2)).squeeze(2) + b_l1
        c1 = torch.clamp(l1_pre, 0.0, 1.0)
        c1_sq = c1 * c1
        w_res1 = (model.res1_base + model.res1_delta)[b64]
        out = out + (c1_sq * w_res1).sum(dim=1)
        if model.has_l2:
            l2_in = torch.cat([c1_sq, c1], dim=1)
            w_l2 = (model.l2_base + model.l2_delta)[b64]
            b_l2 = (model.l2_bias_base + model.l2_bias_delta)[b64]
            l2_pre = torch.bmm(w_l2, l2_in.unsqueeze(2)).squeeze(2) + b_l2
            c2 = torch.clamp(l2_pre, 0.0, 1.0)
            c2_sq = c2 * c2
            w_res2 = (model.res2_base + model.res2_delta)[b64]
            out = out + (c2_sq * w_res2).sum(dim=1)
    if model.has_psqt:
        own_p = _bag(own_idx, model.psqt, model.psqt_factorizer)
        opp_p = _bag(opp_idx, model.psqt, model.psqt_factorizer)
        row_idx = torch.arange(own_idx.shape[0], device=own_idx.device)
        out = out + 0.5 * (own_p[row_idx, b64] - opp_p[row_idx, b64])
    return out


def _encode_fens_padded(fens: list[str], feature_set: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, input_units = hm_dataset.feature_spec(feature_set)
    own = np.full((len(fens), hm_dataset.MAX_ACTIVE), input_units, dtype=np.int32)
    opp = np.full((len(fens), hm_dataset.MAX_ACTIVE), input_units, dtype=np.int32)
    buckets = np.empty(len(fens), dtype=np.int32)
    for idx, fen in enumerate(fens):
        enc = hm_dataset.encode_fen_hm(fen, feature_set=feature_set)
        assert enc is not None
        o, p, b = enc
        own[idx, : len(o)] = o
        opp[idx, : len(p)] = p
        buckets[idx] = b
    return own, opp, buckets


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed")
class HmModelParityTests(unittest.TestCase):
    def test_dense_gemm_and_prefolded_factorizer_match_naive_bmm_forward_and_backward(self) -> None:
        for version in train_nnue_hm.SUPPORTED_VERSIONS:
            with self.subTest(version=version):
                torch.manual_seed(100 + version)
                model = train_nnue_hm.KoiHalfkaHmNet(
                    version=version, hidden_units=32, l1_units=8, l2_units=12
                )
                with torch.no_grad():
                    for p in model.parameters():
                        p.uniform_(-0.25, 0.25)
                own_np, opp_np, bkt_np = _encode_fens_padded(PARITY_FENS, model.feature_set)
                own_t = torch.from_numpy(own_np)
                opp_t = torch.from_numpy(opp_np)
                bkt_t = torch.from_numpy(bkt_np)

                ref = _naive_reference_forward(model, own_t, opp_t, bkt_t)
                ref.square().sum().backward()
                ref_grads = {k: p.grad.detach().clone() for k, p in model.named_parameters()}

                for force_gather in (False, True):
                    model.zero_grad(set_to_none=True)
                    actual = model(own_t, opp_t, bkt_t, force_gather=force_gather)
                    actual.square().sum().backward()
                    self.assertTrue(
                        torch.allclose(ref, actual, atol=1e-5),
                        f"v{version} force_gather={force_gather} max diff={(ref - actual).abs().max().item()}",
                    )
                    for name, param in model.named_parameters():
                        self.assertTrue(
                            torch.allclose(ref_grads[name], param.grad, atol=1e-4),
                            f"v{version} grad mismatch on {name}: {(ref_grads[name] - param.grad).abs().max().item()}",
                        )

    def test_all_six_versions_round_trip_and_match_cpp_engine_with_zero_cp_diff(self) -> None:
        engine_env = os.environ.get("KOI_ENGINE_EXE")
        engine_path = pathlib.Path(engine_env) if engine_env else None
        if engine_path is not None and not engine_path.is_file():
            engine_path = None

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for version in train_nnue_hm.SUPPORTED_VERSIONS:
                with self.subTest(version=version):
                    torch.manual_seed(200 + version)
                    model = train_nnue_hm.KoiHalfkaHmNet(
                        version=version, hidden_units=32, l1_units=8, l2_units=12
                    )
                    with torch.no_grad():
                        for p in model.parameters():
                            p.uniform_(-0.3, 0.3)
                        if model.has_psqt:
                            model.psqt.uniform_(-0.15, 0.15)
                            model.psqt_factorizer.uniform_(-0.05, 0.05)
                    model.project_quant_bounds_()

                    q_params = train_nnue_hm.quantize_hm(model)
                    self.assertTrue(q_params["int16_accumulator_safe"])
                    container, payload_sha = train_nnue_hm.pack_hm_container(q_params)
                    net_path = root / f"test-v{version}.nnue"
                    net_path.write_bytes(container)

                    # Verify nnue_info.py parses & validates checksum cleanly.
                    info = nnue_info.read_container(net_path)
                    self.assertTrue(info["checksum_valid"])
                    self.assertEqual(info["version"], version)
                    self.assertEqual(info["payload_sha256"], payload_sha)

                    # Verify load_hm_nnue_params round-trips scores bit-identically.
                    reloaded = train_nnue_hm.load_hm_nnue_params(net_path)
                    own_np, opp_np, bkt_np = _encode_fens_padded(PARITY_FENS, model.feature_set)
                    py_a = train_nnue_hm.integer_scores_hm(q_params, own_np, opp_np, bkt_np)
                    py_b = train_nnue_hm.integer_scores_hm(reloaded, own_np, opp_np, bkt_np)
                    self.assertTrue(np.array_equal(py_a, py_b))

                    # Verify exact 0-cp-diff against the real compiled C++ engine when available.
                    if engine_path is not None:
                        max_diff, n_checked = train_nnue_hm.verify_with_engine(
                            engine_path, net_path, reloaded, PARITY_FENS
                        )
                        self.assertEqual(n_checked, len(PARITY_FENS))
                        self.assertEqual(max_diff, 0, f"v{version} C++ engine parity mismatch")

    def test_cross_version_warm_start_preserves_exact_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # v9 -> v10 -> v11 -> v13 and v11 -> v14 (HM10 -> HM32).
            torch.manual_seed(303)
            m9 = train_nnue_hm.KoiHalfkaHmNet(version=9, hidden_units=32)
            with torch.no_grad():
                for p in m9.parameters():
                    p.uniform_(-0.2, 0.2)
            m9.project_quant_bounds_()
            q9 = train_nnue_hm.quantize_hm(m9)
            p9 = root / "base-v9.nnue"
            p9.write_bytes(train_nnue_hm.pack_hm_container(q9)[0])
            own10, opp10, bkt10 = _encode_fens_padded(PARITY_FENS, hm_dataset.HM10_FEATURE_SET)
            scores_v9 = train_nnue_hm.integer_scores_hm(q9, own10, opp10, bkt10)

            for dst_ver in (10, 11, 13):
                dst = train_nnue_hm.KoiHalfkaHmNet(version=dst_ver, hidden_units=32, l1_units=8, l2_units=12)
                train_nnue_hm.warm_start_from_nnue(dst, p9)
                q_dst = train_nnue_hm.quantize_hm(dst)
                scores_dst = train_nnue_hm.integer_scores_hm(q_dst, own10, opp10, bkt10)
                self.assertTrue(
                    np.array_equal(scores_v9, scores_dst),
                    f"v9 -> v{dst_ver} warm-start changed scores: {scores_v9} vs {scores_dst}",
                )

            # v11 -> v14 (HM10 -> HM32) exact 0-cp-diff upgrade.
            torch.manual_seed(404)
            m11 = train_nnue_hm.KoiHalfkaHmNet(version=11, hidden_units=32, l1_units=8, l2_units=12)
            with torch.no_grad():
                for p in m11.parameters():
                    p.uniform_(-0.2, 0.2)
            m11.project_quant_bounds_()
            q11 = train_nnue_hm.quantize_hm(m11)
            p11 = root / "base-v11.nnue"
            p11.write_bytes(train_nnue_hm.pack_hm_container(q11)[0])
            scores_v11 = train_nnue_hm.integer_scores_hm(q11, own10, opp10, bkt10)

            m14 = train_nnue_hm.KoiHalfkaHmNet(version=14, hidden_units=32, l1_units=8, l2_units=12)
            train_nnue_hm.warm_start_from_nnue(m14, p11)
            q14 = train_nnue_hm.quantize_hm(m14)
            own32, opp32, bkt32 = _encode_fens_padded(PARITY_FENS, hm_dataset.HM32_FEATURE_SET)
            scores_v14 = train_nnue_hm.integer_scores_hm(q14, own32, opp32, bkt32)
            self.assertTrue(
                np.array_equal(scores_v11, scores_v14),
                f"v11 -> v14 HM32 warm-start changed scores: {scores_v11} vs {scores_v14}",
            )


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed")
class HmTrainerCliTests(unittest.TestCase):
    def test_end_to_end_training_determinism_swa_and_async_streaming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text("\n".join(TOY_CORPUS_LINES * 8) + "\n", encoding="utf-8")
            mmap_dir = root / "mmap_v11"
            hm_dataset.build_mmap_dataset([corpus], mmap_dir, feature_set=hm_dataset.HM10_FEATURE_SET)

            net_a = root / "a.nnue"
            meta_a = root / "a.metadata.json"
            ckpt_a = root / "a.pt"
            common = [
                "--mmap-dir", str(mmap_dir),
                "--version", "11",
                "--hidden-units", "32",
                "--l1-units", "8",
                "--l2-units", "8",
                "--epochs", "2",
                "--swa-top-k", "2",
                "--batch-size", "8",
                "--block-rows", "16",
                "--device", "cpu",
                "--device-cache-mb", "0",
                "--threads", "1",
                "--seed", "42",
                "--band-weight", "0.5",
            ]
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc_a = train_nnue_hm.main(
                    [*common, "--net-out", str(net_a), "--meta-out", str(meta_a), "--float-out", str(ckpt_a)]
                )
            self.assertEqual(rc_a, 0, out_buf.getvalue())
            self.assertIn("pos_s", out_buf.getvalue())
            self.assertTrue(net_a.is_file() and meta_a.is_file() and ckpt_a.is_file())
            meta = json.loads(meta_a.read_text(encoding="utf-8"))
            self.assertEqual(meta["schema"], "koi-nnue-hm-metadata-v1")
            self.assertEqual(meta["format_version"], 11)
            self.assertTrue(meta["int16_accumulator_safe"])

            # Determinism: identical seed + flags produces byte-identical .nnue.
            net_b = root / "b.nnue"
            meta_b = root / "b.metadata.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_b = train_nnue_hm.main([*common, "--net-out", str(net_b), "--meta-out", str(meta_b)])
            self.assertEqual(rc_b, 0)
            self.assertEqual(net_a.read_bytes(), net_b.read_bytes())

            # Zero-epoch float-in export reproduces identical .nnue.
            net_c = root / "c.nnue"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_c = train_nnue_hm.main(
                    [
                        "--mmap-dir", str(mmap_dir),
                        "--version", "11",
                        "--hidden-units", "32",
                        "--l1-units", "8",
                        "--l2-units", "8",
                        "--epochs", "0",
                        "--float-in", str(ckpt_a),
                        "--device", "cpu",
                        "--net-out", str(net_c),
                    ]
                )
            self.assertEqual(rc_c, 0)
            self.assertEqual(net_a.read_bytes(), net_c.read_bytes())

    def test_cli_validation_rejects_invalid_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            net = root / "out.nnue"
            cases = [
                ["--net-out", str(net)],  # neither --mmap-dir nor --corpus
                ["--corpus", str(root / "c.txt"), "--mmap-dir", str(root), "--net-out", str(net)],
                ["--corpus", str(root / "c.txt"), "--net-out", str(net), "--batch-size", "0"],
                ["--corpus", str(root / "c.txt"), "--net-out", str(net), "--swa-top-k", "0"],
                ["--corpus", str(root / "c.txt"), "--net-out", str(net), "--result-lambda", "1.5"],
                ["--corpus", str(root / "c.txt"), "--net-out", str(net), "--meta-out", str(net)],
            ]
            for argv in cases:
                with self.subTest(argv=argv):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        rc = train_nnue_hm.main(argv)
                    self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
