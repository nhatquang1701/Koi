"""Print Koi NNUE container provenance without loading an engine.

Usage:
    python tools/measurement/nnue_info.py artifacts/networks/koi-v11-hm10-h256-l16-l216-selfplay-7m-sf19.nnue [--json] [--verify]

Supports the v4/v5/v6/v8/v9/v10/v11/v12/v13/v14 container layouts (magic, version, four layer sizes,
quantization/scale metadata, quantization/feature-set strings, payload SHA-256
hash, size, and checksum verification). Older v2/v3 layouts print the magic,
version, and raw header length.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys

MAGIC = b"KOI-NNUE"
HEADER = struct.Struct("<8sIIIIIBBBBHHQ")
SCALE_U8_U8_U16 = struct.Struct("<BBH")


class NnueInfoError(RuntimeError):
    """Raised for unusable containers."""


_STREAM_CHUNK_BYTES = 1024 * 1024


def read_container(path: pathlib.Path) -> dict[str, object]:
    if path.exists() and path.is_dir():
        raise NnueInfoError(f"container path is a directory: {path}")
    file_hasher = hashlib.sha256()
    with path.open("rb") as handle:
        header_bytes = handle.read(HEADER.size)
        if len(header_bytes) < HEADER.size or header_bytes[:8] != MAGIC:
            raise NnueInfoError("not a Koi NNUE container")
        file_hasher.update(header_bytes)
        (magic, version, input_units, hidden, buckets, l1,
         byte28, byte29, byte30, byte31,
         quantization_size, feature_set_size, payload_size) = HEADER.unpack_from(header_bytes, 0)
        size_bytes = len(header_bytes)
        info: dict[str, object] = {
            "path": str(path),
            "size_bytes": 0,
            "file_sha256": "",
            "magic": magic.decode(),
            "version": version,
            "input_units": input_units,
            "hidden": hidden,
            "output_buckets": buckets,
            "l1": l1,
            "quantization_size": quantization_size,
            "feature_set_size": feature_set_size,
            "payload_size": payload_size,
            "header_bytes": HEADER.size,
        }
        if version in {9, 10, 11, 12, 13, 14}:
            qa, qb, eval_scale = SCALE_U8_U8_U16.unpack_from(header_bytes, 28)
            info["qa"] = qa
            info["qb"] = qb
            info["eval_scale"] = eval_scale
            if version in {11, 12, 13, 14}:
                info["l1"] = l1 & 0xFFFF
                info["l2"] = (l1 >> 16) & 0xFFFF
                if version == 12:
                    info["pairwise"] = True
                if version == 13:
                    info["psqt"] = True
        elif version == 4 or (version == 8 and input_units == 9216):
            info["hidden_shift"] = byte28
            info["output_shift"] = byte29
            info["perspective_mode"] = "dual" if l1 == 2 else "single"
        elif version in {5, 6, 8}:
            info["hidden_shift"] = byte28
            info["output_shift"] = byte29
            info["l1_shift"] = byte30
            info["l1_diff_shift"] = byte31
        else:
            while True:
                chunk = handle.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                size_bytes += len(chunk)
                file_hasher.update(chunk)
            info["size_bytes"] = size_bytes
            info["file_sha256"] = file_hasher.hexdigest()
            info["layout"] = "unsupported-for-detail"
            return info

        digest_bytes = handle.read(32)
        if len(digest_bytes) < 32:
            raise NnueInfoError("container is truncated before the payload hash")
        file_hasher.update(digest_bytes)
        size_bytes += 32
        info["network_sha256"] = digest_bytes.hex()

        strings_len = quantization_size + feature_set_size
        string_bytes = handle.read(strings_len)
        if len(string_bytes) < strings_len:
            raise NnueInfoError("container is truncated inside header strings")
        file_hasher.update(string_bytes)
        size_bytes += strings_len
        quantization = string_bytes[:quantization_size].decode("ascii", "replace")
        feature_set = string_bytes[quantization_size:].decode("ascii", "replace")

        payload_hasher = hashlib.sha256()
        remaining = payload_size
        while remaining > 0:
            chunk = handle.read(min(_STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                raise NnueInfoError("container is truncated inside the payload")
            file_hasher.update(chunk)
            payload_hasher.update(chunk)
            size_bytes += len(chunk)
            remaining -= len(chunk)
        if handle.read(1):
            raise NnueInfoError("container has unexpected trailing bytes after payload")

        info["size_bytes"] = size_bytes
        info["file_sha256"] = file_hasher.hexdigest()
        payload_sha256 = payload_hasher.hexdigest()
        info["quantization"] = quantization
        info["feature_set"] = feature_set
        info["payload_sha256"] = payload_sha256
        info["checksum_valid"] = payload_sha256 == info["network_sha256"]
        return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("container", type=pathlib.Path)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="exit nonzero unless the embedded payload SHA-256 checksum is valid",
    )
    arguments = parser.parse_args(argv)
    try:
        info = read_container(arguments.container)
    except (OSError, NnueInfoError) as error:
        print(f"nnue_info: {error}", file=sys.stderr)
        return 1
    if arguments.json:
        print(json.dumps(info, indent=2))
    else:
        for key, value in info.items():
            print(f"{key}: {value}")
    if arguments.verify and info.get("checksum_valid") is not True:
        print("nnue_info: payload SHA-256 checksum verification failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
