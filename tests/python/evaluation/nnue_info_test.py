"""Tests for the NNUE container inspector."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "support"))
import unittest_progress  # noqa: E402,F401
INFO_PATH = ROOT / "tools" / "measurement" / "nnue_info.py"
HEADER = struct.Struct("<8sIIIIIBBBBHHQ")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_container(version: int, dims: tuple[int, int, int, int], meta: bytes,
                     feature_set: bytes, payload: bytes,
                     quantization: bytes = b"int16/int8") -> bytes:
    header = HEADER.pack(
        b"KOI-NNUE",
        version,
        dims[0], dims[1], dims[2], dims[3],
        meta[0], meta[1], meta[2], meta[3],
        len(quantization),
        len(feature_set),
        len(payload),
    )
    digest = hashlib.sha256(payload).digest()
    return header + digest + quantization + feature_set + payload


class NnueInfoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.info = _load(INFO_PATH, "nnue_info")

    def test_rejects_non_container_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "bad.nnue"
            path.write_bytes(b"not-a-network" * 4)
            with self.assertRaises(self.info.NnueInfoError):
                self.info.read_container(path)

    def test_reads_v9_halfka_hm_container(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "v9.nnue"
            payload = b"\x01\x02\x03\x04" * 8
            container = _build_container(
                9,
                (7680, 256, 8, 1),
                struct.pack("<BBH", 255, 64, 400),
                b"halfka-hm-v2",
                payload,
            )
            path.write_bytes(container)
            parsed = self.info.read_container(path)
            self.assertEqual(parsed["version"], 9)
            self.assertEqual(parsed["input_units"], 7680)
            self.assertEqual(parsed["hidden"], 256)
            self.assertEqual(parsed["output_buckets"], 8)
            self.assertEqual(parsed["qa"], 255)
            self.assertEqual(parsed["qb"], 64)
            self.assertEqual(parsed["eval_scale"], 400)
            self.assertEqual(parsed["feature_set"], "halfka-hm-v2")
            self.assertTrue(parsed["checksum_valid"])
            self.assertEqual(parsed["file_sha256"], hashlib.sha256(container).hexdigest())
            self.assertNotIn("hidden_shift", parsed)

    def test_reads_v10_halfka_hm_residual_container(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "v10.nnue"
            payload = b"\x05\x06\x07\x08" * 16
            container = _build_container(
                10,
                (7680, 256, 8, 16),
                struct.pack("<BBH", 255, 64, 400),
                b"halfka-hm-v2",
                payload,
            )
            path.write_bytes(container)
            parsed = self.info.read_container(path)
            self.assertEqual(parsed["version"], 10)
            self.assertEqual(parsed["input_units"], 7680)
            self.assertEqual(parsed["hidden"], 256)
            self.assertEqual(parsed["output_buckets"], 8)
            self.assertEqual(parsed["l1"], 16)
            self.assertEqual(parsed["qa"], 255)
            self.assertEqual(parsed["qb"], 64)
            self.assertEqual(parsed["eval_scale"], 400)
            self.assertEqual(parsed["feature_set"], "halfka-hm-v2")
            self.assertTrue(parsed["checksum_valid"])
            self.assertNotIn("hidden_shift", parsed)

    def test_reads_v11_halfka_hm_dual_l2_residual_container(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "v11.nnue"
            payload = b"\x09\x0a\x0b\x0c" * 16
            container = _build_container(
                11,
                (7680, 256, 8, (16 << 16) | 16),
                struct.pack("<BBH", 255, 64, 400),
                b"halfka-hm-v2",
                payload,
            )
            path.write_bytes(container)
            parsed = self.info.read_container(path)
            self.assertEqual(parsed["version"], 11)
            self.assertEqual(parsed["input_units"], 7680)
            self.assertEqual(parsed["hidden"], 256)
            self.assertEqual(parsed["output_buckets"], 8)
            self.assertEqual(parsed["l1"], 16)
            self.assertEqual(parsed["l2"], 16)
            self.assertEqual(parsed["qa"], 255)
            self.assertEqual(parsed["qb"], 64)
            self.assertEqual(parsed["eval_scale"], 400)
            self.assertEqual(parsed["feature_set"], "halfka-hm-v2")
            self.assertTrue(parsed["checksum_valid"])
            self.assertNotIn("hidden_shift", parsed)

    def test_reads_v12_halfka_hm_pairwise_dual_l2_residual_container(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "v12.nnue"
            payload = b"\x0d\x0e\x0f\x10" * 16
            container = _build_container(
                12,
                (7680, 512, 8, (16 << 16) | 16),
                struct.pack("<BBH", 255, 64, 400),
                b"halfka-hm-v2",
                payload,
            )
            path.write_bytes(container)
            parsed = self.info.read_container(path)
            self.assertEqual(parsed["version"], 12)
            self.assertEqual(parsed["input_units"], 7680)
            self.assertEqual(parsed["hidden"], 512)
            self.assertEqual(parsed["output_buckets"], 8)
            self.assertEqual(parsed["l1"], 16)
            self.assertEqual(parsed["l2"], 16)
            self.assertTrue(parsed["pairwise"])
            self.assertEqual(parsed["qa"], 255)
            self.assertEqual(parsed["qb"], 64)
            self.assertEqual(parsed["eval_scale"], 400)
            self.assertEqual(parsed["feature_set"], "halfka-hm-v2")
            self.assertTrue(parsed["checksum_valid"])
            self.assertNotIn("hidden_shift", parsed)

    def test_reads_v13_psqt_and_v14_hm32_containers(self):
        with tempfile.TemporaryDirectory() as directory:
            v13_path = pathlib.Path(directory) / "v13.nnue"
            v13_container = _build_container(
                13,
                (7680, 256, 8, (32 << 16) | 16),
                struct.pack("<BBH", 255, 64, 400),
                b"halfka-hm-v2",
                b"\x11\x12\x13\x14" * 16,
            )
            v13_path.write_bytes(v13_container)
            parsed_v13 = self.info.read_container(v13_path)
            self.assertEqual(parsed_v13["version"], 13)
            self.assertEqual(parsed_v13["input_units"], 7680)
            self.assertEqual(parsed_v13["hidden"], 256)
            self.assertEqual(parsed_v13["output_buckets"], 8)
            self.assertEqual(parsed_v13["l1"], 16)
            self.assertEqual(parsed_v13["l2"], 32)
            self.assertTrue(parsed_v13["psqt"])
            self.assertEqual(parsed_v13["qa"], 255)
            self.assertEqual(parsed_v13["qb"], 64)
            self.assertEqual(parsed_v13["eval_scale"], 400)
            self.assertEqual(parsed_v13["feature_set"], "halfka-hm-v2")
            self.assertTrue(parsed_v13["checksum_valid"])

            v14_path = pathlib.Path(directory) / "v14.nnue"
            v14_container = _build_container(
                14,
                (24576, 256, 8, (32 << 16) | 16),
                struct.pack("<BBH", 255, 64, 400),
                b"halfka-hm32-v1",
                b"\x15\x16\x17\x18" * 16,
            )
            v14_path.write_bytes(v14_container)
            parsed_v14 = self.info.read_container(v14_path)
            self.assertEqual(parsed_v14["version"], 14)
            self.assertEqual(parsed_v14["input_units"], 24576)
            self.assertEqual(parsed_v14["hidden"], 256)
            self.assertEqual(parsed_v14["output_buckets"], 8)
            self.assertEqual(parsed_v14["l1"], 16)
            self.assertEqual(parsed_v14["l2"], 32)
            self.assertNotIn("psqt", parsed_v14)
            self.assertEqual(parsed_v14["qa"], 255)
            self.assertEqual(parsed_v14["qb"], 64)
            self.assertEqual(parsed_v14["eval_scale"], 400)
            self.assertEqual(parsed_v14["feature_set"], "halfka-hm32-v1")
            self.assertTrue(parsed_v14["checksum_valid"])

    def test_reads_v4_dual_perspective_container(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "v4.nnue"
            container = _build_container(
                4,
                (9216, 128, 8, 2),
                bytes([6, 4, 0, 0]),
                b"halfka-king-bucket-v1",
                b"payload-v4",
            )
            path.write_bytes(container)
            parsed = self.info.read_container(path)
            self.assertEqual(parsed["version"], 4)
            self.assertEqual(parsed["perspective_mode"], "dual")
            self.assertEqual(parsed["hidden_shift"], 6)
            self.assertEqual(parsed["output_shift"], 4)
            self.assertTrue(parsed["checksum_valid"])

    def test_reads_v8_halfka_only_vs_threat_containers(self):
        with tempfile.TemporaryDirectory() as directory:
            halfka_path = pathlib.Path(directory) / "v8-halfka.nnue"
            halfka_path.write_bytes(
                _build_container(
                    8,
                    (9216, 128, 8, 0),
                    bytes([7, 12, 0, 0]),
                    b"halfka-king-bucket-v1",
                    b"payload-v8-halfka",
                )
            )
            parsed_halfka = self.info.read_container(halfka_path)
            self.assertEqual(parsed_halfka["version"], 8)
            self.assertEqual(parsed_halfka["perspective_mode"], "single")
            self.assertEqual(parsed_halfka["hidden_shift"], 7)
            self.assertEqual(parsed_halfka["output_shift"], 12)
            self.assertNotIn("l1_shift", parsed_halfka)
            self.assertNotIn("l1_diff_shift", parsed_halfka)
            self.assertTrue(parsed_halfka["checksum_valid"])

            threat_path = pathlib.Path(directory) / "v8-threat.nnue"
            threat_path.write_bytes(
                _build_container(
                    8,
                    (36864, 128, 8, 16),
                    bytes([7, 12, 6, 5]),
                    b"halfka-king-bucket-v1+threat-pairs-v1",
                    b"payload-v8-threat",
                )
            )
            parsed_threat = self.info.read_container(threat_path)
            self.assertEqual(parsed_threat["version"], 8)
            self.assertNotIn("perspective_mode", parsed_threat)
            self.assertEqual(parsed_threat["hidden_shift"], 7)
            self.assertEqual(parsed_threat["output_shift"], 12)
            self.assertEqual(parsed_threat["l1_shift"], 6)
            self.assertEqual(parsed_threat["l1_diff_shift"], 5)
            self.assertTrue(parsed_threat["checksum_valid"])

    def test_detects_payload_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "corrupt.nnue"
            container = bytearray(_build_container(
                9,
                (7680, 256, 8, 1),
                struct.pack("<BBH", 255, 64, 400),
                b"halfka-hm-v2",
                b"abcdefgh",
            ))
            container[-1] ^= 0xFF
            path.write_bytes(bytes(container))
            parsed = self.info.read_container(path)
            self.assertFalse(parsed["checksum_valid"])

    def test_rejects_truncated_and_trailing_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            valid = _build_container(
                9,
                (7680, 256, 8, 1),
                struct.pack("<BBH", 255, 64, 400),
                b"halfka-hm-v2",
                b"12345678",
            )
            truncated = pathlib.Path(directory) / "truncated.nnue"
            truncated.write_bytes(valid[:-1])
            with self.assertRaises(self.info.NnueInfoError):
                self.info.read_container(truncated)

            trailing = pathlib.Path(directory) / "trailing.nnue"
            trailing.write_bytes(valid + b"\x00")
            with self.assertRaises(self.info.NnueInfoError):
                self.info.read_container(trailing)

    def test_verify_flag_exits_nonzero_on_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            valid = _build_container(
                9,
                (7680, 256, 8, 1),
                struct.pack("<BBH", 255, 64, 400),
                b"halfka-hm-v2",
                b"12345678",
            )
            good_path = pathlib.Path(directory) / "good.nnue"
            good_path.write_bytes(valid)
            bad_bytes = bytearray(valid)
            bad_bytes[-1] ^= 0x55
            bad_path = pathlib.Path(directory) / "bad.nnue"
            bad_path.write_bytes(bytes(bad_bytes))

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(self.info.main(["--verify", str(good_path)]), 0)
                self.assertEqual(self.info.main(["--verify", str(bad_path)]), 1)

    def test_json_cli_missing_file_legacy_version_and_header_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            # 1. --json output round-trips as valid JSON.
            good_path = root / "good.nnue"
            good_path.write_bytes(
                _build_container(
                    9,
                    (7680, 256, 8, 1),
                    struct.pack("<BBH", 255, 64, 400),
                    b"halfka-hm-v2",
                    b"12345678",
                )
            )
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                self.assertEqual(self.info.main(["--json", "--verify", str(good_path)]), 0)
            payload = json.loads(stdout_buf.getvalue())
            self.assertEqual(payload["version"], 9)
            self.assertTrue(payload["checksum_valid"])

            # 2. Missing container and directory path exit 1 with clear diagnostics on stderr.
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                self.assertEqual(self.info.main([str(root / "missing.nnue")]), 1)
            self.assertIn("nnue_info:", stderr_buf.getvalue())

            dir_err = io.StringIO()
            with contextlib.redirect_stderr(dir_err):
                self.assertEqual(self.info.main([str(root)]), 1)
            self.assertIn("is a directory", dir_err.getvalue())

            # 3. Legacy v2/v3 layout reports unsupported-for-detail and fails --verify closed.
            legacy_path = root / "v2.nnue"
            legacy_path.write_bytes(
                HEADER.pack(b"KOI-NNUE", 2, 960, 256, 32, 1, 0, 0, 0, 0, 10, 25, 16)
            )
            parsed_legacy = self.info.read_container(legacy_path)
            self.assertEqual(parsed_legacy["layout"], "unsupported-for-detail")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(self.info.main([str(legacy_path)]), 0)
                self.assertEqual(self.info.main(["--verify", str(legacy_path)]), 1)

            # 4. Truncation before the SHA-256 hash and inside header strings raises NnueInfoError.
            trunc_hash = root / "trunc-hash.nnue"
            trunc_hash.write_bytes(
                HEADER.pack(b"KOI-NNUE", 9, 7680, 256, 8, 1, 255, 64, 144, 1, 10, 12, 8) + b"\x00" * 16
            )
            with self.assertRaises(self.info.NnueInfoError):
                self.info.read_container(trunc_hash)

            trunc_strings = root / "trunc-strings.nnue"
            trunc_strings.write_bytes(
                HEADER.pack(b"KOI-NNUE", 9, 7680, 256, 8, 1, 255, 64, 144, 1, 10, 12, 8)
                + b"\x00" * 32
                + b"int16"
            )
            with self.assertRaises(self.info.NnueInfoError):
                self.info.read_container(trunc_strings)

    def test_reads_v5_v6_containers_and_human_readable_cli_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for version, shifts in ((5, bytes([7, 12, 6, 0])), (6, bytes([7, 11, 6, 5]))):
                path = root / f"v{version}.nnue"
                path.write_bytes(
                    _build_container(
                        version,
                        (36864, 128, 8, 16),
                        shifts,
                        b"halfka-king-bucket-v1+threat-pairs-v1",
                        f"payload-v{version}".encode("ascii"),
                    )
                )
                parsed = self.info.read_container(path)
                self.assertEqual(parsed["version"], version)
                self.assertEqual(parsed["input_units"], 36864)
                self.assertEqual(parsed["l1"], 16)
                self.assertEqual(parsed["hidden_shift"], shifts[0])
                self.assertEqual(parsed["output_shift"], shifts[1])
                self.assertEqual(parsed["l1_shift"], shifts[2])
                self.assertEqual(parsed["l1_diff_shift"], shifts[3])
                self.assertNotIn("perspective_mode", parsed)
                self.assertTrue(parsed["checksum_valid"])

            human_out = io.StringIO()
            with contextlib.redirect_stdout(human_out):
                rc = self.info.main([str(root / "v6.nnue")])
            self.assertEqual(rc, 0)
            text = human_out.getvalue()
            self.assertIn("version: 6", text)
            self.assertIn("l1_diff_shift: 5", text)
            self.assertIn("checksum_valid: True", text)


if __name__ == "__main__":
    unittest.main()
